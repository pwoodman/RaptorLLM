# Repository notices for locked dependencies

Some crates omit the repository licence from the published package. The notice generator uses these files for the specific versions listed below. The upstream commit is taken from the published crate metadata. For dual MIT and Apache licences, this table supplies the MIT notice. The font files have separate notices collected from the installed crate.

| Crate | Release | Upstream notice | Local text |
| --- | --- | --- | --- |
| adobe-cmap-parser | 0.4.1 | [Manifest](https://github.com/jrmuizel/adobe-cmap-parser/tree/ac107d55f0d31a9d47955082238ab9e4fb157cdb) | MIT permission text and available author metadata |
| clipboard-win | 5.5.1 | [LICENSE](https://github.com/DoumanAsh/clipboard-win/blob/f5c82a7986ab40b61fc11969cdc10a243e73c175/LICENSE) | [clipboard-win-LICENSE](clipboard-win-LICENSE) |
| delegate | 0.13.5 | [LICENSE-MIT](https://github.com/kobzol/rust-delegate/blob/b129d4cbf4cc499eff7743365dcb0fe5d8d2e820/LICENSE-MIT) | [delegate-LICENSE-MIT](delegate-LICENSE-MIT) |
| ecolor | 0.32.3 | [LICENSE-MIT](https://github.com/emilk/egui/blob/af96e0373c18477b77236e2bfc89735af007b1c2/LICENSE-MIT) | [ecolor-LICENSE-MIT](ecolor-LICENSE-MIT) |
| eframe | 0.32.3 | [LICENSE-MIT](https://github.com/emilk/egui/blob/af96e0373c18477b77236e2bfc89735af007b1c2/LICENSE-MIT) | [ecolor-LICENSE-MIT](ecolor-LICENSE-MIT) |
| egui | 0.32.3 | [LICENSE-MIT](https://github.com/emilk/egui/blob/af96e0373c18477b77236e2bfc89735af007b1c2/LICENSE-MIT) | [ecolor-LICENSE-MIT](ecolor-LICENSE-MIT) |
| egui-winit | 0.32.3 | [LICENSE-MIT](https://github.com/emilk/egui/blob/af96e0373c18477b77236e2bfc89735af007b1c2/LICENSE-MIT) | [ecolor-LICENSE-MIT](ecolor-LICENSE-MIT) |
| egui_glow | 0.32.3 | [LICENSE-MIT](https://github.com/emilk/egui/blob/af96e0373c18477b77236e2bfc89735af007b1c2/LICENSE-MIT) | [ecolor-LICENSE-MIT](ecolor-LICENSE-MIT) |
| emath | 0.32.3 | [LICENSE-MIT](https://github.com/emilk/egui/blob/af96e0373c18477b77236e2bfc89735af007b1c2/LICENSE-MIT) | [ecolor-LICENSE-MIT](ecolor-LICENSE-MIT) |
| epaint | 0.32.3 | [LICENSE-MIT](https://github.com/emilk/egui/blob/af96e0373c18477b77236e2bfc89735af007b1c2/LICENSE-MIT) | [ecolor-LICENSE-MIT](ecolor-LICENSE-MIT) |
| epaint_default_fonts | 0.32.3 | [LICENSE-MIT](https://github.com/emilk/egui/blob/af96e0373c18477b77236e2bfc89735af007b1c2/LICENSE-MIT) | [ecolor-LICENSE-MIT](ecolor-LICENSE-MIT) |
| mslnk | 0.1.8 | [Manifest](https://github.com/dobefore/mslnk/tree/c98989ab23b819cc5c1fa85045005d916d1ad34e) | MIT permission text and available author metadata |
| opus-decoder | 0.1.1 | [LICENSE-MIT](https://github.com/TadeuszWolfGang/Rusopus/blob/82fe31d5d8e5aa6b94f1fc2e306d39c69f27e6e8/LICENSE-MIT) | [opus-decoder-LICENSE-MIT](opus-decoder-LICENSE-MIT) |
| pageant | 0.2.5 | [LICENSE.txt](https://github.com/warp-tech/russh/blob/183a22e8f8f490fa09b6eb7bd044ef99d8c4414f/LICENSE.txt) | [russh-LICENSE.txt](russh-LICENSE.txt) |
| pdf-extract | 0.12.1 | [Manifest](https://github.com/jrmuizel/pdf-extract/tree/47b792ba04c5f3b6e478072b2efb8e1a2a06ec7e) | MIT permission text and available author metadata |
| profiling | 1.0.18 | [LICENSE-MIT](https://github.com/aclysma/profiling/blob/8271551172eb6fa4cba47369aedd93790c623df9/LICENSE-MIT) | [profiling-LICENSE-MIT](profiling-LICENSE-MIT) |
| russh | 0.67.1 | [LICENSE.txt](https://github.com/warp-tech/russh/blob/44cdd087752f990b02e32ed6558c39050d3bc715/LICENSE.txt) | [russh-LICENSE.txt](russh-LICENSE.txt) |
| russh-cryptovec | 0.66.2 | [LICENSE.txt](https://github.com/warp-tech/russh/blob/783e717f416b0d57b4d85ffb64de6853fb519634/LICENSE.txt) | [russh-LICENSE.txt](russh-LICENSE.txt) |
| russh-util | 0.66.0 | [LICENSE.txt](https://github.com/warp-tech/russh/blob/407355ec6e961934e35c0da37ba3a14cf3a40068/LICENSE.txt) | [russh-LICENSE.txt](russh-LICENSE.txt) |
| type1-encoding-parser | 0.1.1 | [Manifest](https://github.com/jrmuizel/type1-encoding-parser/tree/55d193e28c9a5909be02a5b1f91fd3f76b076747) | MIT permission text and available author metadata |

The MinGW import package winapi-x86_64-pc-windows-gnu 0.4.0 declares MIT or Apache licensing in its source headers. The [winapi-rs notice](winapi-LICENSE-MIT) is taken from the locked [winapi 0.3.9 crate](https://crates.io/crates/winapi/0.3.9) in the same project.

The manifest-only rows have no separate root licence text in the published crate or at the recorded repository revision. Keep these rows for attribution review. The metadata does not establish ownership of third-party data in those crates.

## Additional credits from the published sources

The generator attaches these texts only when the corresponding locked dependency is present. It records each distinct text once and groups its users. To regenerate, run the built raptor-notices executable from the repository root with an output filename and the target triple, for example `raptor-notices notices.txt x86_64-unknown-linux-gnu`. The package build consumes that output as THIRD-PARTY-LICENSES.txt.

- The [mslnk README](https://github.com/dobefore/mslnk/blob/c98989ab23b819cc5c1fa85045005d916d1ad34e/README.md) identifies lnk-rs as a source. The [lnk 0.4.1 manifest](https://github.com/lilopkins/lnk-rs/blob/ab8ae81ab3ef47e16f5e0133ef89dd8d6f85ce9c/Cargo.toml) listed Lily Hopkins and Simon Buchan and declared MIT by the time of the mslnk release. The [maintainer's separate notice](https://github.com/lilopkins/lnk-rs/blob/446582df43dc8ecb3b955facdf6c2741a9dd2ec1/LICENSE) appeared later. [lnk-rs-LICENSE](lnk-rs-LICENSE) reproduces that text. The exact source revision used in mslnk remains unspecified.
- The [pdf-extract glyph generator](https://github.com/jrmuizel/pdf-extract/blob/47b792ba04c5f3b6e478072b2efb8e1a2a06ec7e/src/glyphlist-export.py) and [input data](https://github.com/jrmuizel/pdf-extract/blob/47b792ba04c5f3b6e478072b2efb8e1a2a06ec7e/src/glyphlist-extended.txt) identify the Adobe Glyph List. [agl-LICENSE.txt](agl-LICENSE.txt) contains the [Adobe glyph list notice](https://github.com/adobe-type-tools/agl-aglfn/blob/0276763a3cdf204a1badc283d90f5bc7ac13130d/glyphlist.txt#L2-L33) with leading comment markers removed.
- The same generator uses the [additional Apache PDFBox mappings](https://github.com/apache/pdfbox/blob/07d600ddf384d246969f63ba644386d236678a00/pdfbox/src/main/resources/org/apache/pdfbox/resources/glyphlist/additional.txt). [pdfbox-NOTICE.txt](pdfbox-NOTICE.txt) preserves the [upstream NOTICE](https://github.com/apache/pdfbox/blob/07d600ddf384d246969f63ba644386d236678a00/NOTICE.txt), trimming trailing whitespace. The generator shares the standard [Apache 2.0 licence](russh-LICENSE.txt) with the SSH crates.

Review remains open for the [extended glyph data](https://github.com/michal-h21/htfgen/blob/0d9e796ebe9d6f8978f7c069d4922278e8716a75/glyphlist-extended.txt), [TeX-specific mappings](https://github.com/kohler/lcdf-typetools/blob/46fa0a9f2fe86fbd0eb11ac1fc83a1ad43a20615/texglyphlist.txt) and [font metrics](https://github.com/jrmuizel/pdf-extract/blob/47b792ba04c5f3b6e478072b2efb8e1a2a06ec7e/src/core_fonts.rs). The extended glyph file in the published crate matches the linked revision after line ending normalization. The upstream generator does not pin every input. A matching value in a data table cannot establish its origin or terms.
