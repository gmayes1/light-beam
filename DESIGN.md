---
version: alpha
name: Light Beam
description: "Headless bird-photo processing. The interface is a recipe file and a finished picture."
---

# Light Beam design

Light Beam has no window. What people see is a finished JPEG, a report and terminal output.

This file takes Apple's [Human Interface Guidelines: Layout](https://developer.apple.com/design/human-interface-guidelines/layout), as revised on 9 September 2026, and settles what it means for a finished picture and its report. Read it before changing anything people see. If it and Apple's page disagree, Apple's page wins: fix this file in the same change.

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

## If this becomes a viewer or recipe editor

1. **The finished picture fills the window**, on neutral gray, never stretched.
2. **Before and After is the main control.** It floats over the picture on Liquid Glass at the top, and holding a key does the same.
3. **The recipe goes in an inspector on the trailing side**, in the order the tool works: subject, white balance, looks, crop. In a narrow window it is a sheet that leaves the bird in view.
4. **The report's warnings come before its numbers.** "Too small for this size" belongs beside the crop that caused it.
5. **The crop shows on the whole frame**, dimmed outside, with the room in front of the bird visible.
6. On the Mac, nothing to press sits along the bottom edge. On iPad, the picture runs under the sidebar with `backgroundExtensionEffect()`.

Then replace this section with the real screens and their known gaps.
