"""
Super-Compressor: Corpus-Level Photo Library Archive Engine (`.scmp`).

Combines:
  - Personal Corpus Dictionary (0-byte exact duplicates, sub-pixel burst alignment,
    and Day/Night local relighting grids)
  - Psychovisual AV1 coding (`tune=ssim + QM + AQ` and `tune=iq`) with Global
    Lagrange Water-Filling bit allocation targeting >=99% reduction vs raw pixels
    and >=99% MS-SSIM visual match (`scmp99`)
  - 100% Bit-Exact Lossless mode via JPEG XL DCT transcoding & modular coding (`lossless`)
"""

__version__ = "1.0.0"
