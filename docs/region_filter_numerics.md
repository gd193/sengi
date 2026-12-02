# Certified FP32 triangle–box SAT

The filter runs after the exact corner witnesses and strict coordinate
separation. It certifies separation on any remaining SAT axis, or overlap
after every nontrivial axis certifies both interval inequalities. A zero
edge-cross-axis is skipped only when both contributing endpoint
differences are zero. Every finite binary32 input is an integer multiple
of the smallest subnormal, so a rounded difference of zero implies equality
under gradual underflow. An uncertain axis falls through to the existing
FP64 triangle predicate.

The edge axis has only two nonzero components. Both edge endpoints have
the same exact projection, so only one endpoint and the opposite
corner enter the support interval. The plane axis has a point support
because all three corners lie on the plane.

Let `u = 2^-24` and `η = 2^-150` be binary32 unit roundoff and half
the smallest subnormal. Each round-to-nearest operation of finite result
has absolute rounding error at most `u|x| + η` for its exact result `x`.
The FP32 path uses IEEE rounding with gradual underflow. Contraction of a
multiply and an add removes an intermediate rounding.

Let `M` be the largest absolute rounded displacement from the box lower
corner, including the box width. Let `E` be the largest absolute rounded
edge or plane-diagonal component. Both must be in `[2^-30, 2^30]`.
Consequently the degree-two and degree-three products and sums stay finite,
and `η` is bounded by `u/16` times each of `M`, `E`, `E²`, `ME` and
`ME²`.

All original displacement and edge errors are bounded by `2uM` or
`2uE`. A half-width has error at most `2uM`. A centre-relative
coordinate, computed as a lower-origin displacement minus the half-width,
has error at most `6uM`. Exact and rounded centre-relative coordinates
have magnitude below `2M`.

For an edge-cross axis, each of the two projection products has error
at most `13uME`. Allow another `5uME` for their sum or difference.
Each support-radius product has error at most `6uME`, and the two-term
sum adds at most `3uME`. Min and max preserve the largest projection
error. The final addition or subtraction contributes at most `8uME`.
The resulting gap error is below `64uME`.

For the plane, each cross-product component has error at most `20uE²`
and rounded magnitude below `3E²`. A product with a centre-relative
coordinate has error at most `65uME²`, and a product with a half-width
has error at most `30uME²`. The two three-term sums contribute at most
`36uME²` and `15uME²`, respectively. The final gap adds at most
`30uME²`. The total gap error is below `512uME²`.

The implementation uses margins of `128uME` and `1024uME²`.
The extra factor of two covers rounding when forming the margins. Only
strict differences outside these margins certify a sign. Finite, ordered
FP32 coordinates can be compared before widening because the coordinate
test uses extrema and ordering alone.
