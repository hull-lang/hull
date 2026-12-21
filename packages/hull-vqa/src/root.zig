//! Pure Layer 1 `hull-vqa` package:
//! Tier-0 Deterministic Framebuffer Oracles + Region/Seam/Tiling Oracles +
//! Tier-1 Codec-Style I-Frame & Compact Tiled Inspection Sheet Packager +
//! Zero-Dependency PNG Encoder & Hardened Decoder.
//! ZERO `slab_sys`, ZERO external deps, ZERO LLM/local-agent code.

pub const frame = @import("frame.zig");
pub const soa_oracle = @import("soa_oracle.zig");
pub const tier0_oracles = @import("tier0_oracles.zig");
pub const artifact_oracles = @import("artifact_oracles.zig");
pub const region_oracles = @import("region_oracles.zig");
pub const manifest = @import("manifest.zig");
pub const ref_glitch = @import("ref_glitch.zig");
pub const dirty_codec = @import("dirty_codec.zig");
pub const sheet = @import("sheet.zig");
pub const png_enc = @import("png_enc.zig");
pub const png_dec = @import("png_dec.zig");

// Core frame & geometry exports
pub const Rgba8 = frame.Rgba8;
pub const Rgba32f = frame.Rgba32f;
pub const Rect = frame.Rect;
pub const TileCoord = frame.TileCoord;
pub const TileIterator = frame.TileIterator;
pub const FrameView = frame.FrameView;
pub const MutFrameView = frame.MutFrameView;
pub const HdrFrameView = frame.HdrFrameView;
pub const srgbLumaU8 = frame.srgbLumaU8;
pub const srgbLumaF32 = frame.srgbLumaF32;

// Tier-0 framebuffer oracle exports
pub const TILE_SIZE = tier0_oracles.TILE_SIZE;
pub const SSIM_C1 = tier0_oracles.SSIM_C1;
pub const SSIM_C2 = tier0_oracles.SSIM_C2;
pub const OracleError = tier0_oracles.OracleError;
pub const HealthConfig = tier0_oracles.HealthConfig;
pub const FrameHealthReport = tier0_oracles.FrameHealthReport;
pub const checkFramebufferHealth = tier0_oracles.checkFramebufferHealth;
pub const checkFramebufferHealthChecked = tier0_oracles.checkFramebufferHealthChecked;
pub const CompareConfig = tier0_oracles.CompareConfig;
pub const FrameCompareReport = tier0_oracles.FrameCompareReport;
pub const compareFrames = tier0_oracles.compareFrames;
pub const SoaEntityRect = tier0_oracles.SoaEntityRect;
pub const SoaEntityCheck = tier0_oracles.SoaEntityCheck;
pub const SoaProjectionReport = tier0_oracles.SoaProjectionReport;
pub const verifySoaProjection = tier0_oracles.verifySoaProjection;

// Layer-1 visual-artifact oracle exports (temporal flicker + spatial aliasing)
pub const FLICKER_OSC_THRESHOLD = artifact_oracles.FLICKER_OSC_THRESHOLD;
pub const SUDDEN_POP_MULT = artifact_oracles.SUDDEN_POP_MULT;
pub const SUDDEN_POP_TILE_RATIO = artifact_oracles.SUDDEN_POP_TILE_RATIO;
pub const DEFAULT_MAX_FLICKER_PCT = artifact_oracles.DEFAULT_MAX_FLICKER_PCT;
pub const DEFAULT_MAX_TILE_OSC = artifact_oracles.DEFAULT_MAX_TILE_OSC;
pub const ALIASING_ALT_THRESHOLD = artifact_oracles.ALIASING_ALT_THRESHOLD;
pub const ALIASING_LAP4_THRESHOLD = artifact_oracles.ALIASING_LAP4_THRESHOLD;
pub const FlickerConfig = artifact_oracles.FlickerConfig;
pub const TemporalFlickerReport = artifact_oracles.TemporalFlickerReport;
pub const SpatialAliasingReport = artifact_oracles.SpatialAliasingReport;
pub const checkTemporalFlicker = artifact_oracles.checkTemporalFlicker;
pub const checkTemporalFlickerWithConfig = artifact_oracles.checkTemporalFlickerWithConfig;
pub const checkSpatialAliasing = artifact_oracles.checkSpatialAliasing;

// Layer-1 region variance, seam step & tiling periodicity oracle exports
pub const TILING_MIN_LAG = region_oracles.TILING_MIN_LAG;
pub const TILING_MAX_LAG = region_oracles.TILING_MAX_LAG;
pub const RegionVarianceReport = region_oracles.RegionVarianceReport;
pub const SeamAxis = region_oracles.SeamAxis;
pub const SeamStepReport = region_oracles.SeamStepReport;
pub const TilingPeriodicityReport = region_oracles.TilingPeriodicityReport;
pub const checkRegionVariance = region_oracles.checkRegionVariance;
pub const checkSeamStep = region_oracles.checkSeamStep;
pub const checkTilingPeriodicity = region_oracles.checkTilingPeriodicity;

// Tier-1 dirty-rect codec, compact inspection sheet, diff heatmap & RefGlitch exports
pub const DirtyExtractConfig = dirty_codec.DirtyExtractConfig;
pub const DirtyRect = dirty_codec.DirtyRect;
pub const extractDirtyRects = dirty_codec.extractDirtyRects;
pub const ContactCropInput = dirty_codec.ContactCropInput;
pub const PlacedCrop = dirty_codec.PlacedCrop;
pub const ContactSheet = dirty_codec.ContactSheet;
pub const buildContactSheet = dirty_codec.buildContactSheet;
pub const DiffHeatmap = dirty_codec.DiffHeatmap;
pub const buildDiffHeatmap = dirty_codec.buildDiffHeatmap;
pub const Tier0SummaryFlags = dirty_codec.Tier0SummaryFlags;
pub const SoaDeltaEntry = dirty_codec.SoaDeltaEntry;
pub const ManifestInput = dirty_codec.ManifestInput;
pub const computePixelReductionPct = dirty_codec.computePixelReductionPct;
pub const buildManifestJson = dirty_codec.buildManifestJson;
pub const RegionRole = dirty_codec.RegionRole;
pub const MaskedRegion = dirty_codec.MaskedRegion;
pub const RefPairConfig = dirty_codec.RefPairConfig;
pub const RefPairScore = dirty_codec.RefPairScore;
pub const scoreRefPair = dirty_codec.scoreRefPair;

// Compact inspection sheet & compressed PNG exports
pub const DEFAULT_MAX_SHEET_WIDTH = sheet.DEFAULT_MAX_SHEET_WIDTH;
pub const DEFAULT_MAX_SHEET_BYTES = sheet.DEFAULT_MAX_SHEET_BYTES;
pub const InspectionSheetConfig = sheet.InspectionSheetConfig;
pub const InspectionCrop = sheet.InspectionCrop;
pub const ScaledFrame = sheet.ScaledFrame;
pub const CompactSheetResult = sheet.CompactSheetResult;
pub const fitDimensions = sheet.fitDimensions;
pub const downscaleFrame = sheet.downscaleFrame;
pub const buildInspectionSheet = sheet.buildInspectionSheet;
pub const encodeCompactPng = sheet.encodeCompactPng;
pub const buildCompactInspectionSheetPng = sheet.buildCompactInspectionSheetPng;

// Zero-dependency PNG encoder & verifier exports
pub const PNG_SIGNATURE = png_enc.PNG_SIGNATURE;
pub const PngError = png_enc.PngError;
pub const PngInfo = png_enc.PngInfo;
pub const crc32 = png_enc.crc32;
pub const Adler32 = png_enc.Adler32;
pub const encodeRgba8 = png_enc.encodeRgba8;
pub const verifyPngBytes = png_enc.verifyPngBytes;

// Zero-dependency PNG & raw RGBA8 decoder exports
pub const DecodeError = png_dec.DecodeError;
pub const Dimensions = png_dec.Dimensions;
pub const DecodedFrame = png_dec.DecodedFrame;
pub const isPng = png_dec.isPng;
pub const parseDimensions = png_dec.parseDimensions;
pub const parseDimensionsFromPath = png_dec.parseDimensionsFromPath;
pub const decodeRawRgba = png_dec.decodeRawRgba;
pub const decodePng = png_dec.decodePng;

test {
    _ = frame;
    _ = soa_oracle;
    _ = tier0_oracles;
    _ = artifact_oracles;
    _ = region_oracles;
    _ = manifest;
    _ = ref_glitch;
    _ = dirty_codec;
    _ = sheet;
    _ = png_enc;
    _ = png_dec;
    _ = @import("tests.zig");
    _ = @import("tests_hardening.zig");
}
