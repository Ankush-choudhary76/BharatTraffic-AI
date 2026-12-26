# BharatTraffic AI — Annotation Guidelines

## 1. Canonical Classes
`car`, `bus`, `truck`, `motorcycle`, `bicycle`, `auto_rickshaw`, `pedestrian`, `rider`, `traffic_sign`, `traffic_light`.

## 2. Bounding Box Placement
- Draw tight bounding boxes around the visible extent of each object.
- **Occluded Objects**: Annotate the visible portion; do not guess hidden extents beyond reasonable continuity.
- **Truncated Objects**: Annotate objects partially cut off by image borders if >= 20% visible.
- **Small Objects**: Annotate distant traffic signs, lights, and motorcycles if clearly identifiable.
- **Dense Traffic**: Overlapping boxes are expected; do not merge adjacent vehicles into one box.
- **Riders vs. Motorcycles**: Annotate the `rider` (person on two-wheeler) and `motorcycle`/`bicycle` separately, consistent with IDD conventions.
