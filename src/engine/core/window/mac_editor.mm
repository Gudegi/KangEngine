#include "mac_editor.hpp"
#include "engine/core/ui/panel_layout.hpp"
#include <string_view>

#define GLFW_INCLUDE_NONE
#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>
#import <AppKit/AppKit.h>

// Keep AppKit's mouse-down and drag tracking out of GLFW's button stream.
@interface KEEditorDragView : NSView {
    NSPoint anchor;
  @public
    KE::ToolbarGaps gaps;
    CGFloat inset, leading;
}
@end

@implementation KEEditorDragView
- (NSView*)hitTest:(NSPoint)point {
    if (self.hidden || (self.window.styleMask & NSWindowStyleMaskFullScreen) ||
        !NSPointInRect(point, self.frame))
        return nil;
    const NSPoint local = [self convertPoint:point fromView:self.superview];
    if (local.x < leading)
        return nil;
    if (local.y < inset || local.y >= NSHeight(self.bounds) - inset ||
        gaps.workspaces.contains(local.x) || gaps.playback.contains(local.x) ||
        gaps.layout.contains(local.x))
        return self;
    return nil;
}

- (BOOL)acceptsFirstMouse:(NSEvent*)event {
    return YES;
}

- (BOOL)mouseDownCanMoveWindow {
    return NO;
}

- (void)mouseDown:(NSEvent*)event {
    if (event.clickCount == 2) {
        [self.window performZoom:nil];
        return;
    }
    anchor = event.locationInWindow;
    if (NSEvent.pressedMouseButtons & 1)
        [self.window performWindowDragWithEvent:event];
}

- (void)mouseDragged:(NSEvent*)event {
    // A queued drag may already have ended before WindowServer can take
    // ownership. In that case AppKit delivers the movement to this view.
    if (event.clickCount == 2 || (self.window.styleMask & NSWindowStyleMaskFullScreen))
        return;
    const NSPoint cursor = [self.window convertPointToScreen:event.locationInWindow];
    [self.window setFrameOrigin:NSMakePoint(cursor.x - anchor.x, cursor.y - anchor.y)];
}
@end

@interface KEEditorMenuTarget : NSObject <NSMenuItemValidation, NSMenuDelegate>
@property(nonatomic, assign) KE::PanelLayout* layout;
@property(nonatomic) BOOL available;
@property(nonatomic) BOOL editable;
@property(nonatomic, strong) NSMutableArray<NSString*>* commands;
@end

// GLFW/ImGui own keyboard shortcuts, including edits inside text fields.
static NSMenuItem* addCommand(KEEditorMenuTarget* target, NSMenu* menu, NSString* title,
                              NSString* command, bool edit = false) {
    auto* item = [menu addItemWithTitle:title action:@selector(enqueue:) keyEquivalent:@""];
    item.target = target;
    item.representedObject = command;
    item.tag = edit;
    return item;
}

@implementation KEEditorMenuTarget
- (void)menuNeedsUpdate:(NSMenu*)menu {
    // Workspace changes and add-ons affect the list. Only build it when opened.
    [menu removeAllItems];
    auto& layout = *self.layout;
    for (size_t i = 0; i < KE::layoutModeNames.size(); ++i) {
        NSString* title = @(KE::layoutModeNames[i]);
        auto* item = addCommand(self, menu, title, title);
        item.state = layout.getLayoutMode() == static_cast<KE::UILayoutMode>(i)
                         ? NSControlStateValueOn : NSControlStateValueOff;
    }
    [menu addItem:[NSMenuItem separatorItem]];
    layout.visitViewPanels([&](KE::PanelLayout::PanelMenuItem panel) {
        if (panel.firstTool)
            [menu addItem:[NSMenuItem separatorItem]];
        NSString* command = [@"panel:" stringByAppendingString:@(panel.name)];
        auto* item = addCommand(self, menu, @(panel.label), command);
        item.state = panel.visible ? NSControlStateValueOn : NSControlStateValueOff;
    });
    [menu addItem:[NSMenuItem separatorItem]];
    addCommand(self, menu, @"Reset Dock Layout", @"reset");
}
- (BOOL)validateMenuItem:(NSMenuItem*)item {
    return self.available && (!item.tag || self.editable);
}
- (void)enqueue:(NSMenuItem*)item {
    [self.commands addObject:item.representedObject];
}
@end

namespace KE {

struct MacEditor::Impl {
    NSWindow* window;
    NSWindowTitleVisibility title;
    bool transparent, fullSize;
    CGFloat originalCenter = 0;
    KEEditorDragView* dragView;
    id resizeObserver;
    KEEditorMenuTarget* target;
    NSMutableArray<NSMenuItem*>* menus;

    void setFullSizeContent(bool enabled) {
        // Changing the mask preserves content size, which can shrink a window
        // that GLFW already maximized by the height of the old title bar.
        const NSRect frame = window.frame;
        const bool zoomed = !(window.styleMask & NSWindowStyleMaskFullScreen) && window.zoomed;
        if (enabled)
            window.styleMask |= NSWindowStyleMaskFullSizeContentView;
        else
            window.styleMask &= ~NSWindowStyleMaskFullSizeContentView;
        if (zoomed && !NSEqualRects(window.frame, frame))
            [window setFrame:frame display:YES animate:NO];
    }

    NSMenu* addMenu(NSString* title, NSInteger index) {
        NSMenu* bar = NSApp.mainMenu;
        auto* item = [bar insertItemWithTitle:title action:nil keyEquivalent:@""
                                     atIndex:MIN(index, bar.numberOfItems)];
        item.submenu = [[NSMenu alloc] initWithTitle:title];
        [menus addObject:item];
        return item.submenu;
    }
};

MacEditor::MacEditor(GLFWwindow* handle, bool projectMenus, PanelLayout& layout)
    : _impl(std::make_unique<Impl>()) {
    auto& state = *_impl;
    NSWindow* window = glfwGetCocoaWindow(handle);
    state.window = window;
    state.title = window.titleVisibility;
    state.transparent = window.titlebarAppearsTransparent;
    state.fullSize = window.styleMask & NSWindowStyleMaskFullSizeContentView;
    window.titleVisibility = NSWindowTitleHidden;
    window.titlebarAppearsTransparent = YES;
    if (!state.fullSize)
        state.setFullSizeContent(true);
    state.dragView = [KEEditorDragView new];
    [window.contentView addSubview:state.dragView];
    // On leaving full screen AppKit reattaches the controls at their default
    // height. Center them before the system animates the restored window.
    state.resizeObserver = [NSNotificationCenter.defaultCenter
        addObserverForName:NSWindowDidEndLiveResizeNotification object:window queue:nil
        usingBlock:^(NSNotification*) {
            const CGFloat height = NSHeight(_impl->dragView.bounds);
            if (height > 0)
                layoutTitlebar(height);
        }];

    // Keep the GLFW application and Window menus, including Quit, minimize
    // and full-screen behavior. Remove only KE's entries on teardown.
    state.menus = [NSMutableArray array];
    state.target = [KEEditorMenuTarget new];
    state.target.commands = [NSMutableArray array];
    state.target.layout = &layout;
    NSMenu* file = state.addMenu(@"File", 1);
    if (projectMenus) {
        for (const auto& item : projectFileMenu) {
            if (std::string_view(item.action) == "save")
                [file addItem:[NSMenuItem separatorItem]];
            NSString* title = [@(item.title) stringByReplacingOccurrencesOfString:@"..." withString:@"…"];
            addCommand(state.target, file, title, @(item.action), true);
        }
        [file addItem:[NSMenuItem separatorItem]];
    }
    addCommand(state.target, file, @"Close Window", @"exit");

    NSMenu* edit = state.addMenu(@"Edit", 2);
    if (projectMenus) {
        addCommand(state.target, edit, @"Undo", @"undo", true);
        addCommand(state.target, edit, @"Redo", @"redo", true);
        [edit addItem:[NSMenuItem separatorItem]];
    }
    addCommand(state.target, edit, @"Preferences…", @"preferences");

    NSMenu* view = state.addMenu(@"View", 3);
    view.delegate = state.target;
    addCommand(state.target, state.addMenu(@"Help", NSApp.mainMenu.numberOfItems),
               @"Keyboard & Mouse Help", @"help");
}

MacEditor::~MacEditor() {
    auto& state = *_impl;
    [NSNotificationCenter.defaultCenter removeObserver:state.resizeObserver];
    for (NSMenuItem* item in state.menus)
        [item.menu removeItem:item];
    NSWindow* window = state.window;
    if (state.originalCenter > 0)
        layoutTitlebar(2 * state.originalCenter);
    [state.dragView removeFromSuperview];
    if (!state.fullSize)
        state.setFullSizeContent(false);
    window.titlebarAppearsTransparent = state.transparent;
    window.titleVisibility = state.title;
}

float MacEditor::layoutTitlebar(float toolbarHeight) {
    auto* window = _impl->window;
    auto* view = _impl->dragView;
    // In full screen the controls live in AppKit's overlay. Reclaim their
    // space for KE, keeping the windowed inset until the buttons reattach.
    if (window.styleMask & NSWindowStyleMaskFullScreen)
        return 0.0f;
    auto* zoom = [window standardWindowButton:NSWindowZoomButton];
    auto* content = window.contentView;
    auto* frame = content.superview;
    if (!frame || ![zoom isDescendantOf:frame])
        return view->leading;

    // AppKit lays out the title bar again on resize. Measure the actual
    // button center in logical points so repeated frames never add an offset.
    const NSRect button = [zoom convertRect:zoom.bounds toView:frame];
    const CGFloat center = frame.isFlipped ? NSMidY(button) - NSMinY(frame.bounds)
                                           : NSMaxY(frame.bounds) - NSMidY(button);
    if (!_impl->originalCenter)
        _impl->originalCenter = center;
    const CGFloat delta = toolbarHeight * .5 - center;
    if (fabs(delta) >= .5 / window.backingScaleFactor) {
        // Move the title bar as a unit so the native hit targets and hover
        // effects follow the buttons without changing their horizontal spacing.
        NSView* group = zoom.superview;
        while (group && group.superview != frame)
            group = group.superview;
        if (group && group != content) {
            NSPoint origin = group.frame.origin;
            origin.y += frame.isFlipped ? delta : -delta;
            [group setFrameOrigin:origin];
        }
    }
    view->leading = NSMaxX(button) - NSMinX(content.frame);
    return view->leading;
}

void MacEditor::setDragAreas(const ToolbarGaps& gaps, float height, float inset, bool enabled) {
    auto* view = _impl->dragView;
    auto* content = view.superview;
    const NSRect bounds = content.bounds;
    const CGFloat y = content.isFlipped ? NSMinY(bounds) : NSMaxY(bounds) - height;
    const NSRect frame = NSMakeRect(NSMinX(bounds), y, NSWidth(bounds), height);
    if (!NSEqualRects(view.frame, frame))
        view.frame = frame;
    view->gaps = gaps;
    view->inset = inset;
    const bool hidden = !enabled;
    if (view.hidden != hidden)
        view.hidden = hidden;
}

std::string MacEditor::takeCommand(bool available, bool editable) {
    auto* target = _impl->target;
    target.available = available;
    target.editable = editable;
    if (!target.commands.count)
        return {};
    NSString* action = target.commands.firstObject;
    [target.commands removeObjectAtIndex:0];
    if (!available)
        return {};

    // Keep panel names separate from project and history command IDs.
    if ([action hasPrefix:@"panel:"]) {
        target.layout->togglePanel([action substringFromIndex:@"panel:".length].UTF8String);
        return {};
    }
    for (size_t i = 0; i < layoutModeNames.size(); ++i) {
        if ([action isEqualToString:@(layoutModeNames[i])]) {
            target.layout->setLayoutMode(static_cast<UILayoutMode>(i));
            return {};
        }
    }
    return action.UTF8String;
}

} // namespace KE
