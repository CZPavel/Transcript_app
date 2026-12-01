# Third-party audio notices

The Windows portable build uses PyAV and FFmpeg shared libraries. This notice records the actual V03 build environment, not every possible PyAV build.

## PyAV

PyAV 17.0.0, installed from the `cp311-abi3-win_amd64` wheel, is licensed under BSD-3-Clause. The installed wheel's license is included as `licenses/PyAV-LICENSE.txt`. Source and release information are available at https://github.com/PyAV-Org/PyAV/tree/v17.0.0 and https://pypi.org/project/av/17.0.0/.

## FFmpeg

The bundled `av.libs` libraries identify themselves as FFmpeg 8.0.1. The build's `avformat_license()` reports `LGPL version 3 or later`. The corresponding FFmpeg LGPL v3 and GPL v3 texts are included in `licenses/FFmpeg-COPYING.LGPLv3.txt` and `licenses/FFmpeg-COPYING.GPLv3.txt`. FFmpeg copyright and licensing information is available at https://ffmpeg.org/legal.html. Upstream FFmpeg 8.0.1 source is available at https://ffmpeg.org/releases/ffmpeg-8.0.1.tar.xz.

The local DLL reports this configuration:

```text
--disable-static --enable-shared --libdir=/c/cibw/vendor/lib --prefix=/c/cibw/vendor --disable-programs --disable-doc --disable-libxml2 --disable-lzma --disable-libtheora --disable-libfreetype --disable-libfontconfig --disable-libbluray --disable-libopenjpeg --enable-mediafoundation --enable-version3 --disable-alsa --disable-gnutls --enable-libdav1d --enable-libmp3lame --enable-libopencore-amrnb --enable-libopencore-amrwb --enable-libopus --enable-libspeex --enable-libsvtav1 --enable-libvorbis --enable-libvpx --enable-libwebp --enable-libopenh264 --disable-libxcb --enable-zlib --enable-libx264 --enable-libx265 --enable-nvenc --enable-nvdec --enable-amf --enable-libvpl --disable-encoder='avui,dca,mlp,opus,s302m,sonic,sonic_ls,truehd,vorbis' --disable-decoder=sonic --disable-libjack --disable-indev=jack
```

The wheel also contains DLLs for libraries including dav1d, LAME, Ogg, OpenCORE AMR, OpenH264, Opus, Speex, SVT-AV1, Vorbis, VPx, WebP, x264, x265, zlib, and compiler runtime libraries. These components have their own licensing terms. `avformat_license()` describes the FFmpeg library and does not establish licensing compliance for every included component.

The [PyAV v17.0.0 wheel workflow](https://github.com/PyAV-Org/PyAV/blob/v17.0.0/.github/workflows/tests.yml) fetches the vendor build pinned in its [FFmpeg configuration](https://github.com/PyAV-Org/PyAV/blob/v17.0.0/scripts/ffmpeg-latest.json). The pin is [pyav-ffmpeg 8.0.1-5](https://github.com/PyAV-Org/pyav-ffmpeg/releases/tag/8.0.1-5), which provides the Windows x86-64 archive. The vendor tag contains the [build recipe and downstream patches](https://github.com/PyAV-Org/pyav-ffmpeg/tree/8.0.1-5).

A complete corresponding-source package and the notices for every bundled dependency still need verification before redistribution. The upstream FFmpeg archive is one input to that review.
