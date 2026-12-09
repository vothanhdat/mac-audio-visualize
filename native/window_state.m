#import <AppKit/AppKit.h>
#include <stdbool.h>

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
