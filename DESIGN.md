---
version: alpha
name: Light Beam
description: "Headless bird-photo processing. The interface is a recipe file and a finished picture."
---

# Light Beam design

Light Beam has no window. What people see is a finished JPEG, a report and terminal output.

Layout follows Apple's [Human Interface Guidelines: Layout](https://developer.apple.com/design/human-interface-guidelines/layout), as revised on 9 September 2026. Read this file before changing anything people see. If it and Apple's page disagree, Apple's page wins: fix this file in the same change.

## Pictures

- `auto_crop` decides the layout of the photo. Keep the whole bird in frame with room around it, and more room in front of it than behind.
- Cropping never stretches. A forced ratio such as `4:5` changes the frame, not the bird.
- The report says when a crop is too small for its destination. Don't enlarge it silently.

## Terminal output

- `bird_focus` prints tab-separated columns with a header row. Other tools read them, so add new columns at the end.
- `look_pipeline` prints one summary line, the file name first.
- Errors go to standard error. Don't depend on color.

## Before you finish

1. Look at the finished picture at full size and at phone size.
2. Try a bird near the edge of the frame, and a portrait frame.

## If this gets a window or a screen

A viewer or recipe editor would be the likely first case. The photo fills the window, and controls float over its edges.

Follow the Layout page in full. The rules that shape a first version:

- Start from system structures, such as `NavigationSplitView`, `TabView` or a `Form`.
- Put the most important thing at the top, on the leading edge.
- Choose layouts from size classes and available space, never from the device model or orientation.
- Stay inside the safe areas. Only backgrounds run past them.
- Use text styles so text follows Dynamic Type, and let rows stack as it grows.
- Set controls apart from content with Liquid Glass and scroll edge effects, not solid bars.
- On the Mac, keep controls and critical information away from the bottom of the window.

Then replace this section with the real design: colors, type, spacing, components and known gaps.
