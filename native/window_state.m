#import <AppKit/AppKit.h>
#import <objc/runtime.h>
#include <stdbool.h>

@interface VAWindowButtonHover : NSObject
@property(nonatomic, weak) NSView *view;
@end

@implementation VAWindowButtonHover

- (void)setButtonsHidden:(BOOL)hidden {
    NSWindow *window = self.view.window;
    for (NSUInteger kind = NSWindowCloseButton; kind <= NSWindowZoomButton; kind++) {
        NSButton *button = [window standardWindowButton:kind];
        if (button.isHidden != hidden) {
            button.hidden = hidden;
        }
    }
}

- (void)updateButtonsAtLocation:(NSPoint)location {
    NSView *view = self.view;
    if (view.window.styleMask & NSWindowStyleMaskFullScreen) {
        return;
    }
    const CGFloat width = 96;
    const CGFloat height = 36;
    NSRect bounds = view.bounds;
    CGFloat top = view.isFlipped ? NSMinY(bounds) : NSMaxY(bounds) - height;
    NSRect corner = NSMakeRect(NSMinX(bounds), top, width, height);
    NSPoint cursor = [view convertPoint:location fromView:nil];
    [self setButtonsHidden:!NSPointInRect(cursor, corner)];
}

- (void)mouseMoved:(NSEvent *)event {
    [self updateButtonsAtLocation:event.locationInWindow];
}

- (void)mouseEntered:(NSEvent *)event {
    [self updateButtonsAtLocation:event.locationInWindow];
}

- (void)mouseExited:(NSEvent *)__unused event {
    if (!(self.view.window.styleMask & NSWindowStyleMaskFullScreen)) {
        [self setButtonsHidden:YES];
    }
}

- (void)windowWillEnterFullScreen:(NSNotification *)__unused notification {
    [self setButtonsHidden:NO];
}

- (void)updateButtonVisibility:(NSNotification *)__unused notification {
    NSWindow *window = self.view.window;
    if (window.occlusionState & NSWindowOcclusionStateVisible) {
        [self updateButtonsAtLocation:window.mouseLocationOutsideOfEventStream];
    } else if (!(window.styleMask & NSWindowStyleMaskFullScreen)) {
        [self setButtonsHidden:YES];
    }
}

@end

void va_window_enable_button_auto_hide(void *ns_view) {
    NSView *view = (__bridge NSView *)ns_view;
    NSWindow *window = view.window;
    VAWindowButtonHover *hover = [[VAWindowButtonHover alloc] init];
    hover.view = view;
    // AppKit leaves the tracking area's owner unretained.
    static char hoverKey;
    objc_setAssociatedObject(view, &hoverKey, hover, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    [view addTrackingArea:[[NSTrackingArea alloc] initWithRect:NSZeroRect
        options:NSTrackingMouseEnteredAndExited | NSTrackingMouseMoved
            | NSTrackingActiveAlways | NSTrackingInVisibleRect
        owner:hover userInfo:nil]];

    NSNotificationCenter *notifications = NSNotificationCenter.defaultCenter;
    [notifications addObserver:hover selector:@selector(windowWillEnterFullScreen:)
        name:NSWindowWillEnterFullScreenNotification object:window];
    [notifications addObserver:hover selector:@selector(updateButtonVisibility:)
        name:NSWindowDidExitFullScreenNotification object:window];
    [notifications addObserver:hover selector:@selector(updateButtonVisibility:)
        name:NSWindowDidChangeOcclusionStateNotification object:window];
    [notifications addObserver:hover selector:@selector(updateButtonVisibility:)
        name:NSWindowDidResizeNotification object:window];
    [hover updateButtonVisibility:nil];
}

// AppKit preserves this aspect ratio during live resizing from any edge.
void va_window_set_square(void *ns_view, bool square) {
    NSView *view = (__bridge NSView *)ns_view;
    NSWindow *window = view.window;
    if (!square) {
        window.contentAspectRatio = NSZeroSize;
        return;
    }

    NSRect oldFrame = window.frame;
    NSSize content = [window contentRectForFrameRect:oldFrame].size;
    CGFloat side = MAX(content.width, content.height);
    NSScreen *screen = window.screen ?: NSScreen.mainScreen;
    NSRect visible = screen.visibleFrame;
    if (screen) {
        CGFloat maxWidth = NSWidth(visible) - (NSWidth(oldFrame) - content.width);
        CGFloat maxHeight = NSHeight(visible) - (NSHeight(oldFrame) - content.height);
        side = MIN(side, MIN(maxWidth, maxHeight));
    }
    NSSize minimum = window.contentMinSize;
    side = MAX(side, MAX(minimum.width, minimum.height));
    NSRect frame = [window frameRectForContentRect:NSMakeRect(0, 0, side, side)];
    frame.origin = NSMakePoint(NSMidX(oldFrame) - NSWidth(frame) / 2,
                               NSMidY(oldFrame) - NSHeight(frame) / 2);
    if (screen) {
        frame.origin.x = MAX(NSMinX(visible), MIN(frame.origin.x, NSMaxX(visible) - NSWidth(frame)));
        frame.origin.y = MAX(NSMinY(visible), MIN(frame.origin.y, NSMaxY(visible) - NSHeight(frame)));
    }

    window.contentAspectRatio = NSMakeSize(1, 1);
    [window setFrame:frame display:YES];
}
