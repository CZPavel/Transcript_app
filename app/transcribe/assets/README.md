# Speech enhancement asset

- `std.rnnn` is used by the optional `arnndn` preprocessing chain.
- Source used for this workstation setup: `richardpl/arnndn-models` (`std.rnnn`).
- The application degrades gracefully to `highpass + speechnorm` if this asset is missing.
