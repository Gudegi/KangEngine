"""Hierarchical channel selection shared by motion tools and local add-ons."""

from kangengine import imgui


class ChannelTree:
    """Browse channels by stable ID and display path without changing the document.

    Paths map each channel ID to a tuple of group names followed by a leaf label.
    Group identity includes the entire path, so repeated leaf names are safe.
    """

    def __init__(self, paths):
        self.paths = paths
        self.pinned = set()
        self.locked = set()
        self.collapsed = set()
        self.query = ""
        self.filter = "Focus"
        self._terms = {key: " ".join(path[-2:]).casefold() for key, path in paths.items()}
        self._nodes = {path: key for key, path in paths.items()}
        self._layout = self._counts = None

    def _rows(self, focus, counts):
        term = self.query.strip().casefold()
        # Rebuild only on changes to the visible set or authored counts.
        token = term, self.filter, tuple(focus), frozenset(self.pinned)
        if token != self._layout or counts is not self._counts:
            self._layout = token
            self._counts = counts
            if term:
                keys = [key for key, text in self._terms.items() if term in text]
            elif self.filter == "Rig":
                keys = self.paths
            elif self.filter == "Keyed":
                keys = [key for key in self.paths if counts.get(key) or key in self.pinned]
            elif self.filter == "Pinned":
                keys = [key for key in self.paths if key in self.pinned]
            else:
                shown = self.pinned.union(focus)
                keys = [key for key in self.paths if key in shown]

            # Children may be interleaved in a skeleton or an add-on's input.
            children = {(): []}
            totals = {}
            for key in keys:
                path = self.paths[key]
                # Filtered results omit long chains of unrelated ancestors.
                start = 1 if self.filter == "Rig" and not term else max(1, len(path) - 1)
                parent = ()
                for depth in range(start, len(path) + 1):
                    node = path[:depth]
                    if node not in totals:
                        children[parent].append(node)
                        children[node] = []
                        totals[node] = 0
                    totals[node] += counts.get(key, 0)
                    parent = node

            def walk(parent, depth):
                for node in children[parent]:
                    yield node, self._nodes.get(node), depth, totals[node]
                    if children[node]:
                        yield from walk(node, depth + 1)

            self._rows_cache = list(walk((), 0))
            if self.filter == "Focus" and not term:
                self._leaves = tuple(dict.fromkeys((*focus, *keys)))
            else:
                self._leaves = tuple(key for _, key, _, _ in self._rows_cache if key is not None)
        return self._rows_cache

    def leaves(self, focus, counts):
        """Return filtered channel IDs, including those in folded groups."""
        self._rows(focus, counts)
        return self._leaves

    def folded_groups(self):
        """Map visible descendants to the outermost collapsed path for summary tracks."""
        if not self.collapsed:
            return {}
        groups = {}
        folded = None
        for path, key, depth, _ in self._rows_cache:
            if folded and depth <= folded[0]:
                folded = None
            if key is None and not folded and path in self.collapsed:
                folded = depth, path
            elif key is not None and folded:
                groups[key] = folded[1]
        return groups

    def draw(self, label, active, focus, counts, *, height=0.0):
        """Return a clicked leaf ID. Supply fresh counts when authored keys change."""
        from . import ui

        self.filter = ui.choice(label, ("Focus", "Keyed", "Rig", "Pinned"), self.filter, stretch=True)
        query = ui.text_input(f"Search {label}", self.query)
        if query != self.query:
            self.query = query
            if query.strip():
                self.collapsed.clear()
        clicked = None
        visible = imgui.begin_child(label, height=height, border=True)
        try:
            if not visible:
                return None
            rows = self._rows(focus, counts)
            if not rows:
                ui.hint("No matching channels.")
            hidden_depth = None
            for idx, (path, key, depth, count) in enumerate(rows):
                if hidden_depth is not None and depth > hidden_depth:
                    continue
                hidden_depth = None
                group = key is None
                opened = path not in self.collapsed
                action = imgui._channel_row(
                    idx, path[-1], depth, count, group, opened, key == active,
                    key in self.pinned, key in self.locked,
                )
                if action == "toggle":
                    self.collapsed ^= {path}
                    opened = not opened
                elif action == "select":
                    clicked = key
                elif action == "pin":
                    self.pinned ^= {key}
                elif action == "lock":
                    self.locked ^= {key}
                if group and not opened:
                    hidden_depth = depth
        finally:
            imgui.end_child()
        return clicked
