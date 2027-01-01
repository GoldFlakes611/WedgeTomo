"""Rebuild the IMOD 5.1.12 catalog offline from the H0 observations and installation.

Run with --imod /path/to/installed/imod --source /path/to/imod-src.
Only the generated JSON is required for discovery. The tables below are original
annotations. Native option spellings, aliases and PIP argument shapes come from
the checked Autodoc files. Keep omitted native defaults distinct from explicit
zero, empty selectors and the narrower values used in actual jobs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import defaultdict
from io import BytesIO
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
H0 = ROOT / "evidence/stage-5/H0"
OUTPUT = ROOT / "src/wedgetomo/catalogs/imod.json"
SOURCES = {
    "alignframes": ["mrc/alignframes.cpp", "mrc/framealign.cpp"],
    "alignlog": ["pysrc/alignlog"],
    "beadtrack": ["flib/beadtrack/beadtrack.cpp"],
    "ctfphaseflip": ["mrc/ctfphaseflip.cpp"],
    "ctfplotter": ["ctfplotter/main.cpp", "ctfplotter/myapp.cpp"],
    "imodchopconts": ["imodutil/imodchopconts.cpp"],
    "model2point": ["flib/model/model2point.f90"],
    "mtffilter": ["flib/image/mtffilter.f90"],
    "newstack": ["flib/image/newstack.f90"],
    "point2model": ["imodutil/point2model.c"],
    "tilt": ["flib/tilt/tilt.cpp"],
    "tiltalign": ["flib/tiltalign/input_vars.cpp", "flib/tiltalign/tiltalign.cpp"],
    "tiltxcorr": ["flib/model/tiltxcorr.f90"],
    "xfproduct": ["flib/image/xfproduct.f"],
    "xftoxg": ["flib/image/xftoxg.f90"],
}
# Result families and scientific readback to use for the common controls.
PRODUCTS = {
    "alignframes": (
        "aligned sums / trajectory and residual statistics",
        "shifts, dose history, gain orientation and corrected full and half sums",
    ),
    "alignlog": (
        "selected alignment statistics",
        "selected records against the original fit log",
    ),
    "beadtrack": (
        "fiducial tracks / optional 3D points and elongations",
        "track identities, gaps, residuals and held-out coordinates",
    ),
    "ctfphaseflip": (
        "CTF-corrected stack",
        "phase, defocus gradient, strip boundaries and corrected pixels",
    ),
    "ctfplotter": (
        "per-view defocus table / power spectrum fits",
        "zero positions, underfocus, astigmatism and phase",
    ),
    "imodchopconts": (
        "segmented model contours",
        "ordered points, overlaps and surface identities",
    ),
    "model2point": (
        "model coordinate table",
        "IDs, section numbers and subpixel coordinates",
    ),
    "mtffilter": (
        "filtered images or volume",
        "frequency response, accumulated dose and filtered pixels",
    ),
    "newstack": (
        "assembled or transformed stack / optional metadata",
        "view identity, interpolation, origin and transformed samples",
    ),
    "point2model": ("IMOD point model", "point identities, coordinates and sampling"),
    "tilt": (
        "tomogram, reprojections or projected model / reconstruction log",
        "held-out locations, hand, full-lattice peak and RMS errors, sampling and filter",
    ),
    "tiltalign": (
        "fitted geometry / residuals / optional local coefficients",
        "track residuals, local and global transforms and held-out coordinates",
    ),
    "tiltxcorr": (
        "relative or warp transforms, or patch tracks",
        "displacement sign, per-view patch coordinates and missing tracks",
    ),
    "xfproduct": (
        "composed transformations",
        "ordered matrix products on off-axis points",
    ),
    "xftoxg": (
        "global transformations",
        "signed accumulated transforms and reference frame",
    ),
}
PIP = {
    "I": "int",
    "F": "float",
    "B": "bool",
    "FN": "path",
    "PF": "path",
    "CH": "str",
    "LI": "int_list",
    "IP": "int_list",
    "IT": "int_list",
    "IA": "int_list",
    "FP": "float_list",
    "FT": "float_list",
    "FA": "float_list",
}
COVERAGE = {"*": "common", "~": "experimental", "!": "excluded", "?": "undocumented"}

# Annotations use the following columns.
# [coverage]Name JSON-default-or-dash unit summary | limits | requires | excludes | overrides | min:max or choices
# Multiword units use underscores. A dash as a boolean default means an absent
# switch (false). Other dashes denote an omitted or context-dependent value.
SPECS: dict[str, str] = {}
SPECS["tilt"] = """
*InputProjections - file Read the projection stack|First positional path if omitted. Use aligned data unless UseUnalignedImages is selected
*OutputFile - file Write the tomogram or requested projection result|Second positional path if omitted
*TILTFILE - degrees Read one ordered angle per projection|Otherwise use ANGLES or valid header tilts||ANGLES|header angles
*XTILTFILE - degrees Apply per-view X rotations|All-zero list has no effect. Subtract the global XAXISTILT value from each entry
*ZFACTORFILE - file Supply tiltalign depth-dependent corrections|Required for applying the Z factors of a local fit
*LOCALFILE - file Apply a spatial tiltalign solution|At least two regions per axis. Preserve matching Z factors and image sampling||SIRTIterations,UseRayIntersections
BoundaryInfoFile - file Identify boundaries for direct parallel output|Chunked writing only||PARALLEL,RotateBy90
WeightAngleFile - degrees Compute angular weights from the complete series|Keep identical during leave-one-out controls|||selected-view weight spacing
WeightFile - relative_weight Apply a factor per exposure|Ignored when taking logarithms|||unit exposure weights
*WIDTH - px Set reconstruction width|Defaults to projection width. Internal SIRT requires matching width||||1:
*SLICE - zero-based_rows Select first and last Y rows and optional step|All rows by default. Only step 1 works in this build. Pair -1,-1 initializes chunk output with TOTALSLICES
TOTALSLICES - zero-based_rows Set the whole output interval for chunked writing|Supply SLICE or ZMinAndMaxReproj for each part||PARALLEL,RotateBy90
*THICKNESS 10 px Set reconstructed depth before any output-axis permutation|Applies to the Z axis of the specimen||||1:
*OFFSET [0,0] degrees,px Add an angular offset and optional X displacement of the axis|Positive angle rotates a section anticlockwise. X displacement is relative to NX/2
*SHIFT [0,0] px Translate a reconstructed section in X and optionally Z|Positive right and up. Internal SIRT disallows X shifts
*ANGLES - degrees Assign ordered projection tilts directly|One per view across all entries, otherwise use the file or header||TILTFILE|header angles
XSubsetLoadRatio - ratio Load a padded X subregion|For subset reconstruction. 1.2 suggested||SIRTIterations,RecFileToReproject
*XAXISTILT 0 degrees Correct a global tilt about X|Affects the interpretation of XTILTFILE
COMPFRACTION 1 fraction Set the fraction of measured depth affected by compression|Use with measured compression||||0:1
COMPRESS - ratio Assign measured Z compression per projection|One entry per view, otherwise unit compression
*FULLIMAGE - px Declare original unaligned X and Y size|Needed with an off-center subset or scaled global or local geometry||||1:
*SUBSETSTART [0,0] zero-based_px Locate the lower left of the aligned region within the full image|Negative values accommodate a larger aligned image|FULLIMAGE
*IMAGEBINNED 1 factor Account for prior binning of projection data|Scale spatial dimensions and coordinates, including SHIFT, WIDTH, THICKNESS, SLICE and SUBSETSTART|||unbinned spatial entries|1:
ExpandedByFactor 1 factor Account for expansion in newstack|Parallel SLICE and TOTALSLICES already include this adjustment||RecFileToReproject,UseUnalignedImages|spatial scaling|0.01:
ReferenceSDofScaling - density Compensate linear scaling for binning-related SD changes|Positive reference, binned projections larger than 10 px and no log. Uses the central middle-view sample|||linear output scale
LOCALSCALE - ratio Set image scale relative to local fitting|Default derives from relative pixel spacing|LOCALFILE||spacing-derived scale
*LOG - density Add a pedestal and take the logarithm|Ensure positive shifted values|||WeightFile
*RADIAL - cycles/px_or_Fourier_bins Attenuate the ramp above a cutoff with Gaussian falloff|Default no low pass. Fractional values below 1 scale by width, cutoff truncated to bins. 0.5 cycles/px is Nyquist. Sigma is falloff divided by √2 unless FalloffIsTrueSigma||HammingLikeFilter||0:
*FalloffIsTrueSigma - switch Interpret the second RADIAL value as sigma|Legacy conversion otherwise multiplies by √0.5|RADIAL||legacy sigma conversion
MultiplyByGaussian - switch Multiply the full ramp by the Gaussian|Otherwise replace the high-frequency tail. HammingLikeFilter forces multiplication||FiltersInFile
HammingLikeFilter - cycles/px Multiply by a Gaussian reaching about 6% at Nyquist|Sigma equals 0.438 times the gap to Nyquist||RADIAL,FiltersInFile|MultiplyByGaussian|0:0.5
*DENSWEIGHT [2] intervals,relative_weight Set angular-density neighbors per side and optional weights|0 disables. Supply either count alone or count plus that many weights. Source defaults to 1/(i−0.5) from i=1 despite Autodoc describing equal weights||ExactFilterSize
ExactFilterSize - unbinned_px Select object size for exact filters|High-frequency plateau. Ignored with FlatFilterFraction||DENSWEIGHT,FakeSIRTiterations,FiltersInFile|ramp filter|1:
FakeSIRTiterations 0 iterations Modify the ramp to approximate SIRT|Filter approximation only||ExactFilterSize,FiltersInFile,FlatFilterFraction|ramp filter|0:
FiltersInFile - file Supply radial profiles instead of a ramp|Height 1, one section per included view, width a multiple of half the padded size or that multiple plus one||FakeSIRTiterations,ExactFilterSize,HammingLikeFilter,MultiplyByGaussian,FlatFilterFraction,RecFileToReproject,SIRTIterations,UseUnalignedImages|ramp filter
~UseRayIntersections - switch Use area overlap to backproject and reproject|Experimental SIRT method according to Autodoc. Requires COSINTERP 0, no X tilt and CPU||LOCALFILE,ZFACTORFILE,UseGPU
*INCLUDE - one-based_views Reconstruct only selected projections|Defaults to all otherwise eligible projections||EXCLUDELIST2||1:
*EXCLUDELIST2 - one-based_views Omit selected projections|By default none are excluded||INCLUDE||1:
*COSINTERP [1,2] order,sampling_factor Choose cosine stretch interpolation and optional oversampling|Order 0 disables, 1 linear, 2 quadratic, 3 cubic. Positive factor defaults to 2. GPU, local or raw data, internal SIRT, tilt beyond ±80°, supersampling or low memory can disable stretching|||order 0 disables the sampling factor
XTILTINTERP 1 order Interpolate angled slices from vertical sections|0 computes directly, 1 linear, 2 quadratic, 3 cubic||||0,1,2,3
SuperSampleFactor 1 factor Backproject on a finer grid|Values above 1 suppress cosine stretching||SIRTIterations,RecFileToReproject|COSINTERP|1:8
ExpandInputLines - switch Pad Fourier lines before supersampling|Costs additional memory|SuperSampleFactor||projection line spacing
UseUnalignedImages - switch Combine raw-stack and local transforms during backprojection|Requires additional image buffers and 2D filtering|AlignTransformFile|ExpandedByFactor,ExpandInputLines,SIRTIterations,RecFileToReproject,FiltersInFile|COSINTERP
*UseGPU - device Request GPU backprojection|0 selects the best GPU, positive IDs start at 1. CPU default unless requested by environment. Require the separate CUDA binary and activity proof||UseRayIntersections,ThresholdedReproj|IMOD_USE_GPU,IMOD_USE_GPU2 takes precedence over the option|0:
*ActionIfGPUFails [0,0] action_code Control GPU failure for explicit and environment requests respectively|0 continue after diagnostic, 1 warn, 2 fail. Both actions must be 2 for a required device run||||0:2
*MODE 2 MRC_mode Select output representation|0 byte, 1 signed short, 2 float, 6 unsigned short, 12 half float for MRC. IMOD_WRITE_FLOATS_16BIT may affect implicit MRC output||||0,1,2,6,12
*SCALE [0,1] density,factor Add a constant then multiply the output|Allow for mode range and any SD correction
MASK - px Taper outside complete cylindrical coverage|Absent means no mask. Signed margin clipped at ±width/50
*PERPENDICULAR true switch Store X,−Z,Y sections perpendicular to the specimen plane|Default orientation||PARALLEL,RotateBy90
PARALLEL - switch Write parallel slices in reversed hand|Changes handedness. No parallel chunk output||PERPENDICULAR,RotateBy90,TOTALSLICES,SIRTIterations
*RotateBy90 - switch Write parallel slices while preserving hand|No parallel chunk output||PERPENDICULAR,PARALLEL,TOTALSLICES,SIRTIterations
*AdjustOrigin - switch Propagate stack origin through size and shift changes|Legacy centered origin otherwise|||legacy origin
TITLE - text Label the output|At most 50 characters. Default TILT label depends on reconstruction or reprojection
BaseRecFile - file Modify an existing reconstruction by adding or subtracting views|Same dimensions. Supply BaseNumViews unless subtracting for SIRT
BaseNumViews - views Specify how many views contributed to the base|Omit for SubtractFromBase -1|BaseRecFile|||1:
SubtractFromBase - one-based_views Select views for subtraction|0 subtracts all included, −1 subtracts for SIRT|BaseRecFile
MinMaxMean - density Set explicit minimum, maximum and mean intensity|Used for incremental padding. Despite Autodoc IT the reader takes three floats|||projection header statistics
REPROJECT - degrees Select angles for image reprojection|Uses computed slices or RecFileToReproject||ViewsToReproject,SIRTIterations,ProjectModel
ViewsToReproject - one-based_views Select original projections to reproduce|Default included views. 0 selects all|RecFileToReproject|REPROJECT,SIRTIterations,ProjectModel||0:
RecFileToReproject - file Read the matching reconstruction for reprojection or SIRT|Use its original geometry and sampling||ProjectModel,ExpandedByFactor,UseUnalignedImages,SuperSampleFactor,FiltersInFile
XMinAndMaxReproj - zero-based_px Restrict tomogram X coordinates|Full width by default|RecFileToReproject|||0:
YMinAndMaxReproj - zero-based_px Restrict tomogram thickness coordinates|Full thickness by default|RecFileToReproject|||0:
ZMinAndMaxReproj - zero-based_px Restrict coordinates along the tilt axis|Entire range by default. Use -1,-1 for chunk initialization|RecFileToReproject
ThresholdedReproj - density,sign,fraction Project only values passing a threshold|Sign ±1, last value ≥1 sums, smaller values mark interpolated neighbors|RecFileToReproject|SIRTSubtraction,SIRTIterations|GPU disabled
FlatFilterFraction - fraction Mix a flat filter into the ramp|0 to 1 selects mixture, above 1 chooses SIRT normalization||FakeSIRTiterations,FiltersInFile|ExactFilterSize|0:
*SIRTIterations 0 iterations Compute internal SIRT iterations|Requires matching full width, even X, centered axis, no variable X tilt or X shifts. Starts with flat fraction 1 unless overridden or resuming||LOCALFILE,ZFACTORFILE,PARALLEL,RotateBy90,SuperSampleFactor,UseUnalignedImages,FiltersInFile,REPROJECT,ViewsToReproject,ThresholdedReproj|COSINTERP|0:
SIRTSubtraction - switch Produce original minus reprojected images|Match projection widths||ThresholdedReproj
StartingIteration - iteration Number SIRT reports and measure residual differences|Uses central portions of computed slices
VertBoundaryFile - file Locate parallel vertical-slice temporary files|For chunked writes|VertSliceOutputFile
VertSliceOutputFile - file Save the last vertical SIRT slices for restart|Requires fixed X-axis tilt and vertical interpolation|SIRTIterations
VertForSIRTInput - switch Resume using stored vertical sections directly|Use a prior VertSliceOutputFile product|SIRTIterations,RecFileToReproject
ConstrainSign 0 sign Constrain difference updates to one sign|−1 negative, 0 unconstrained, 1 positive||||-1,0,1
ProjectModel - file Reproject an IMOD model onto its source images|Keep geometry identical to the corresponding volume||REPROJECT,ViewsToReproject,RecFileToReproject|output becomes a model
SkipTurnedOffPoints - switch Exclude points hidden by the stored threshold|Uses contour values|ProjectModel
AngleOutputFile - file Write point angles and optional defocus|One-based IDs and X then Y then Z rotations in degrees|ProjectModel
AlignTransformFile - file Supply image alignment transforms|Required for raw input or reporting original-image rotations
DefocusFile - nm Read underfocus-positive values for projected model points|One per view|AngleOutputFile
PixelForDefocus - nm/px,switch Set sampling and inversion flag for focus calculations|Default projection spacing and no inversion. Second value 0 or 1|DefocusFile
!DONE - switch End legacy line input|Obsolete, can discard later settings
!FBPINTERP - order Discontinued interpolation parameter|Retired in 4.0.20
!REPLICATE - legacy Discontinued replication control|Retired in 4.0.21
DebugOutput - switch Print debugging information
InternalSIRTSlices [0,0] mode Write internal projection and reconstruction diagnostics|Projection selector 0–2 and slice selector 0–4|SIRTIterations
TextureType - mode Choose a CUDA texture layout|−1 layered 2D, 0 2D, 1 3D. Hardware and geometry control eligibility. Some single slices force 2D|||automatic texture choice|-1,0,1
BorderForSuperSample 40 px Extend each edge of the fine slice before final cropping|In output pixels. Autodoc F, implementation reads an integer|SuperSampleFactor|||0:
"""

ANGLES = """
*FirstTiltAngle - degrees Start a regular tilt sequence|Supply one source of angles|TiltIncrement|TiltFile,TiltAngles
*TiltIncrement - degrees Advance each successive view by this signed angle|Supply one source of angles|FirstTiltAngle|TiltFile,TiltAngles
*TiltFile - degrees Read the ordered list of tilt angles|One angle per projection||FirstTiltAngle,TiltIncrement,TiltAngles
*TiltAngles - degrees Supply the ordered angles directly|One angle per projection across all entries||FirstTiltAngle,TiltIncrement,TiltFile
*AngleOffset 0 degrees Add a constant to all input tilts
"""

SPECS["tiltalign"] = (
    ANGLES
    + """
*ModelFile - file Fit a fiducial or patch contour model|Required. At least two views with usable tracks
*ImageFile - file Use header geometry from the image supporting the model|Otherwise use supplied geometry or model header|||ImageSizeXandY,ImageOriginXandY,ImagePixelSizeXandY
ImageSizeXandY - px Specify dimensions without the original image|Defaults to model dimensions, ignored with ImageFile||||1:
ImageOriginXandY - Å Supply the original image origin|Defaults to model information, ignored with ImageFile
ImagePixelSizeXandY - Å/px Set the horizontal and vertical image sampling|Defaults to model information, ignored with ImageFile. Both positive
*UnbinnedPixelSize - nm/px Calibrate residuals and local spacing|Positive sampling before binning. Otherwise residuals in pixels|||pixel residual units
*ImagesAreBinned 1 factor Scale original axis shifts into fitted-image coordinates|Also multiplies UnbinnedPixelSize when supplied||||1:
*OutputModelFile - file Write the 3D fiducial solution|Ignored if OutputModelAndResidual supplied
*OutputResidualFile - file Write the per-observation residuals|Ignored if OutputModelAndResidual supplied
OutputModelAndResidual - path Set the common output prefix for model and residuals|Adds .3dmod and .resid|||OutputModelFile,OutputResidualFile
OutputFilledInModel - file Fill missing observations from predictions adjusted by nearby errors|Included views only. Ignored for patch tracks. Local estimates replace global
OutputTopBotResiduals - path Separate residuals for top and bottom surfaces|Requires SurfacesToAnalyze 2|SurfacesToAnalyze
*OutputFidXYZFile - file Export fitted fiducial coordinates
FixedXYZInputFile - file Initialize local fits with supplied fiducial positions|One XYZ row per marker. Use FixXYZCoordinates to hold them fixed|LocalAlignments
*OutputTiltFile - degrees Export fitted tilt angles including beam adjustment
OutputUnadjustedTiltFile - degrees Save fitted angles before beam adjustment
*OutputXAxisTiltFile - degrees Export the per-view X-axis tilts|Keep alongside the transforms when beam tilt or X tilt contributes
*OutputTransformFile - file Write the affine transforms for the stack|Required even with local output
*OutputZFactorFile - file Export depth corrections for apparent stretch|Use with 2D alignment when correcting an axially varying stretch
IncludeStartEndInc - one-based_views Specify first, last and stride for the selected views|Default includes all views with measurements||IncludeList,ExcludeList||1:
*IncludeList - one-based_views Select measured views|Default includes all views with measurements||IncludeStartEndInc,ExcludeList||1:
*ExcludeList - one-based_views Skip a subset of measured views|Default excludes none||IncludeStartEndInc,IncludeList||1:
*RotationAngle 0 degrees Initialize the in-plane tilt axis|Counterclockwise positive from Y to the raw tilt axis
SeparateGroup - one-based_views Group a set of views separately during automapping|Repeat for each group||||1:
*NoSeparateTiltGroups 0 mode Allow tilt groups to span separate view sets|1 for patch tracks, 2 for any model, 0 preserves groups|||SeparateGroup for tilt mapping only|0,1,2
ProjectionStretch - switch Solve for skew of the projection axes|Only the skew component is identifiable
*BeamTiltOption 0 mode Choose a fixed beam tilt, joint minimization or a search|0 fixed, 1 fit, 2 scan. Use a single rotation or remove stretch variables. Preserve X-axis corrections||||0,1,2
FixedOrInitialBeamTilt 0 degrees Set beam tilt about X|Fixed with BeamTiltOption 0, otherwise initial
RotationFixedView - one-based_view Anchor the selected rotation at the initial angle|Positive RotOption only|RotOption|||1:
CompReferenceView - one-based_view Fix compression to unity at the selected view|Required if solving compression. Avoid a tilt constrained to zero|CompOption|||1:
*ResidualReportCriterion 3 SD Select high-residual points for reporting|Positive uses overall statistics, negative uses nearby views
*SurfacesToAnalyze 0 surfaces Fit planes through the solved coordinates|0 omit, 1 or 2 fit. Does not alter the global solution||||0,1,2
*MetroFactor 0.25 factor Set the minimizer step scale|Positive step factor
*MaximumCycles 1000 cycles Bound variable-metric optimization
*AxisZShift 0 unbinned_px Move the fitted axis in specimen depth|Relative to fiducial centroid unless ShiftZFromOriginal. 1000 selects midrange
*ShiftZFromOriginal - switch Use original axis as the origin for Z shifts|Useful after correlation alignment|||centroid-relative Z shift
AxisXShift 0 unbinned_px Move the tilt axis horizontally relative to center
*RobustFitting - switch Reduce weights for inconsistent observations|Check minimum populations and reported convergence
*WeightWholeTracks - switch Apply one robust weight per patch track|Ignored with true bead contours. Changes default group sizes|RobustFitting||point-wise weights
*KFactorScaling 1 factor Rescale the robust Tukey cutoff|Positive multiple of 4.685, smaller means more down-weighting|RobustFitting
WarnOnRobustFailure - switch Return a warning after a failed robust global fit|The ordinary solution is restored. Local runs always warn, including a global-stage failure|RobustFitting||global error exit
MinWeightGroupSizes [100,65] observations Set minimum populations for global and local robust groups|Defaults change to 30,20 for whole patch tracks|RobustFitting|||1:
*CrossValidate - mode Assess predictions on omitted measurements|Explicit 0 off for the pinned controls. 1 global and local, 2 local only. Source lacks an explicit initialization|||TILTALIGN_SKIP_CROSS_VAL suppresses this calculation|0,1,2
FractionToLeaveOut 0.1 fraction Choose the held-out fraction|Source reads a scalar despite Autodoc FP. Source computes default clamp(0.1 × training count, 0.04, 0.1)|CrossValidate|||0.01:0.2
LeaveOutPredictAndPad [3,1] views Specify contiguous predicted points and padding on either side|0 first value omits whole contours. Negative padding forces patch-track interpretation even without validation|||negative padding overrides model interpretation
CVCoverageTargetOrFactor 12000 points_or_factor Set prediction target or coverage factor|Values ≥100 are counts. Help incorrectly marks a boolean while source reads a float. Use numeric standard input in this build|CrossValidate
CVMinAndMaxCoverageFactor [0.3,5] ratio Bound achieved coverage for a target count|Positive ordered pair. Help incorrectly marks a boolean while source reads a float pair. Use numeric standard input in this build|CrossValidate
RandomSeed 1234567 seed Reproduce the choice of held-out points|0 uses the clock|CrossValidate
TestSetIntervalOrFrac - fraction_or_interval Reserve independent test fiducials|Fraction through 0.75 or interval ≥2. No subsampling of patch tracks|CrossValidate
*LocalAlignments - switch Fit local corrections to the global solution|Supply local variables, otherwise they remain fixed. Keep the global transform and local coefficients together|OutputLocalFile
*OutputLocalFile - file Write local fit grids and correction terms|Mandatory for local alignment|LocalAlignments
*TargetPatchSizeXandY [700,700] px Choose target local dimensions|Default when counts omitted. Grid follows fiducial extent, allowing 5% excess. Use fractional overlap|LocalAlignments|NumberOfLocalPatchesXandY||1:
*NumberOfLocalPatchesXandY - patches Set explicit local grid dimensions|CreatedDayStamp ≥1658 scales counts by fiducial extent. Earlier commands span the image|LocalAlignments|TargetPatchSizeXandY||1:
*MinSizeOrOverlapXandY [0.5,0.5] fraction_or_px Set minimum local overlaps or legacy patch sizes|Each fraction below 1. Sizes above 1 only with explicit counts and CreatedDayStamp below 1658|LocalAlignments|||0:
*MinFidsTotalAndEachSurface [8,3] fiducials Expand patches until the required counts are met|Total then minimum on each surface when analyzing two|LocalAlignments|||0:
*FixXYZCoordinates - switch Hold fiducials fixed during local fitting|Uses global or explicitly supplied positions|LocalAlignments
*LocalOutputOptions [0,0,0] switch Select local per-view parameters, coordinates and high residuals for reporting|Three binary selectors, in that order|LocalAlignments|||0:1
*CreatedDayStamp 0 days_since_2020-01-01 Select command-file compatibility behavior|Values ≥1658 use the occupied fiducial range for local patch counts|||legacy local patch placement
"""
)


def solution_options() -> str:
    """Share names and constraints that native global and local fits share."""
    rows = []
    labels = {
        "Rot": "rotation",
        "Tilt": "tilt",
        "Mag": "magnification",
        "Comp": "compression",
        "XStretch": "X stretch",
        "Skew": "skew",
        "XTilt": "X-axis tilt",
    }
    for prefix in ("", "Local"):
        local = "local " if prefix else ""
        dep = "LocalAlignments" if prefix else ""
        for stem, title in labels.items():
            if prefix and stem == "Comp":
                continue
            base = prefix + stem
            label = local + title
            group = "4 linear, 3 block" if stem == "XStretch" else "3 linear, 4 block"
            choices = "0,1,2,3,4"
            note = f"0 fixed, 1 independent, 2 obsolete mapping, {group} groups"
            if prefix and stem not in ("Rot", "Tilt"):
                note += ". Local Autodoc documents only 0–3"
                choices = "0,1,2,3"
            if stem == "Rot":
                note += ", −1 shared rotation"
                choices = "-1," + choices
            elif stem == "Tilt":
                note = (
                    "0 fixed. 1 anchor specified view, 2 minimum tilt, 3 both. "
                    "4 obsolete mapping. 5 linear or 6 block groups. 7 or 8 add "
                    "a second fixed view to 5 or 6. The reader uses minimum tilt "
                    "and TiltSecondFixedView for 7 and 8 despite the documented first anchor"
                )
                choices = "0,1,2,3,4,5,6,7,8"
                rows += [
                    f"*{base}FixedView - one-based_view Anchor a {label} variable|Documented for modes 1,3,7,8. Source reads it for 1,3|{base}Option|||1:",
                    f"*{base}SecondFixedView - one-based_view Anchor a second {label} variable|Required for modes 7 and 8|{base}Option|||1:",
                ]
            elif stem == "Comp":
                note += ". Use CompReferenceView and two fixed tilts"
            elif stem == "Mag":
                rows.append(
                    f"*{base}ReferenceView - one-based_view Set {label} to one at a reference view|Defaults to the minimum absolute tilt|{dep}|||1:"
                )
            mode = 4 if stem == "Tilt" else 2
            rows += [
                f"*{base}Option 0 mode Select the {label} solution|{note}|{dep}|||{choices}",
                f"*{base}DefaultGrouping - views Set nominal {label} group size|Required for automatic grouping|{base}Option|||1:",
                f"{base}NondefaultGroup - views Change {label} grouping over a range|First view, last view and group size. Repeat for further ranges|{base}DefaultGrouping||{base}DefaultGrouping in the specified range",
                f"~{base}Mapping - variable_ID Group {label} variables explicitly|Marked obsolete in tiltalign.adoc:1151. Mode {mode} needs one identity per view|{base}Option",
            ]
    return "\n".join(rows)


SPECS["tiltalign"] += solution_options()

SPECS["alignlog"] = """
m - switch List model variable mappings
*e - switch Report errors and measurement-to-variable ratio|Includes prediction errors if computed
*s - switch Report the solution by view
*l - switch Report patch locations, sizes, populations and mean errors|Local fits only
c - switch Print fitted marker coordinates
*r - switch Select observations exceeding the residual threshold
a - switch Show surface fits and suggested angle corrections
b - switch Report RMS objectives during a beam tilt scan
*w - switch Compare weighted and unweighted robust statistics|Includes held-out errors and benefit if available
p - switch Extract the subset used for project logs
"""

SPECS["xfproduct"] = """
*InputFile1 - file Apply this transformation first|First positional file
*InputFile2 - file Apply this transformation second|Second positional file, composed after InputFile1
*OutputFile - file Write the composed transformation|Third positional file
*ScaleShifts [1,1] factor Convert translations into a common frame before composing|One factor per file. Warping scales must agree with the relative sampling
OneXformToMultiply - zero-based_index Apply a singleton to just one member of a series|Default applies to all. No effect if both series have multiple entries||||0:
"""
SPECS["xftoxg"] = """
*InputFile - file Read relative transforms|First positional file
*GOutputFile - file Write cumulative transforms|Second positional file, otherwise .xf becomes .xg
*NumberToFit 7 sections Select the fitting neighborhood|0 global, 1 fit all, otherwise neighbor count. Positive values conflict with ReferenceSection||||0:
*ReferenceSection - one-based_section Keep this section unchanged in global alignment|Must be present in input. Requires NumberToFit omitted or zero|||defaults NumberToFit to 0|1:
OrderOfPolynomialFit 1 degree Select polynomial degree for trend fitting|1 linear
HybridFits 0 mode Remove trends in a subset of parameters|0 off, 1 rotation, 2 translations, 3 both, 4 includes size. Needs a nonzero fit neighborhood||||0,1,2,3,4
RangeOfAnglesInAverage 999 degrees Limit center estimation to a contiguous angular range|Uses the largest group inside this range
RobustFit - switch Estimate the center with iterative weights|Separate rotation/magnification and shift fits
KFactorScaling 1 factor Set robust bisquare threshold relative to 4.685|Source takes a float despite help declaring integer|RobustFit
MaximumIterations 200 iterations Limit robust reweighting|Negative requests diagnostic output|RobustFit
IterationParams [0.2,0.02,0.04] fraction Set the zero-weight fraction and two convergence limits|Second value for ordinary convergence, third for oscillation|RobustFit
"""
SPECS["imodchopconts"] = """
*InputModel - file Read unsegmented contours|First positional file
*OutputModel - file Write a model with the selected splits|Second positional file
*LengthOfPieces - points Set the length of each output contour|Positive count above the overlap or −1 for max(16, Z/5). Positive lengths exclude NumberOfPieces. Omit both to leave lengths unchanged||BreakAtColors
*MinimumOverlap 4 points Set minimum shared observations per pair|Less than length. Default 0 at length 1. −1 forces disjoint pieces of varying sizes||BreakAtColors||-1:
NumberOfPieces - pieces Compute length from longest contour divided by target count|Cannot combine with a positive LengthOfPieces||BreakAtColors||1:
*AssignSurfaces - switch Keep the original contour identity in surface numbers|Replaces original surfaces and invalidates their detailed information||BreakAtColors|existing surface assignments
BreakAtColors - mode Partition by color changes|1 create surfaces, 2 create objects||LengthOfPieces,MinimumOverlap,NumberOfPieces,AssignSurfaces||1,2
ObjectsToDo - one-based_objects Select which objects to process|All by default||||1:
"""
SPECS["model2point"] = """
*InputFile - file Read a native model|First positional file
*OutputFile - file Export a point table|Second positional file
*FloatingPoint true switch Keep fractional point positions|Set explicitly if MODEL2POINT_INTEGERS is defined||IntegerOutput|MODEL2POINT_INTEGERS
IntegerOutput - switch Round coordinates to the nearest integer|Do not use on subpixel fits||FloatingPoint,ZCoordinatesFromZero|floating default
*ScaledCoordinates - switch Apply original pixel spacing and origin|Otherwise export image index coordinates. Output units Å
*ObjectAndContour - switch Include both object and contour identifiers
Contour - switch Include contour numbers
*NumberedFromZero - switch Start object and contour numbering at zero|Otherwise IDs start at 1
*ZCoordinatesFromZero - switch Add 0.5 to Z coordinates|Bottom face becomes 0 instead of −0.5. Requires floating output||IntegerOutput
PointSizes - switch Append per-point radii|Missing values use the object sphere radius
TimesForContours - switch Append a time index at the first point of a contour|After any size and before values. Missing times yield zero
ValuesInLastColumn 0 mode Select additional numeric values|1 per point, −1 at the start of each contour, 0 omit||||-1,0,1
FillValue 0 scalar Substitute for absent model values|Only for optional value columns|ValuesInLastColumn
MeshVertexCoordinates 0 mode Export mesh vertices|0 off, 1 objects without contours, 2 all meshes. Always floating|||integer output for vertices|0,1,2
"""
SPECS["point2model"] = """
*InputFile - file Read a coordinate table|First positional file
*OutputFile - file Write the point model|Second positional file
*OpenContours - switch Create open contours instead of closed contours|||ScatteredPoints
ScatteredPoints - switch Treat positions as independent points|||OpenContours
PointsPerContour 0 points Limit the number of points per contour|0 no limit. Input must omit contour IDs||||0:
PlanarContours - switch Split sequential observations when Z changes|Input must omit contour IDs
*NumberedFromZero - switch Interpret object and contour numbers as zero-based|Otherwise one-based
*ZCoordinatesFromZero - switch Interpret the lower face of the first voxel as Z zero|Subtracts 0.5 to enter integer-centered model coordinates
PointSizes - switch Read a point radius after Z
SetAsDefaultSize - switch Preserve default object radius semantics|Store −1 for sizes equal to the sphere radius|PointSizes,SphereRadius
ValuesInLastColumn 0 mode Read additional measurement values|1 every point, −1 first row of a contour, 0 no value. Omission with a value column can shift coordinate interpretation||||-1,0,1
DisplayFlags 0 bitmask Set the display of stored values|Bits 1 show values, 2 false color||||0:3
TimesForContours - switch Read a time index on each contour's first row|After any size and before any value
CircleSize 0 px Set circle radius|0 off||||0:
SphereRadius 0 px Set sphere radius|0 off||||0:
LineWidthIn2D 0 px Set 2D line width|0 leave native styling||||0:
LineThicknessIn3D 0 px Set 3D line width|0 leave native styling||||0:
ColorOfObject - RGB Assign one RGB triple per object|Repeat in object order||||0:255
NameOfObject - text Assign an object label|Repeat in object order
*ImageForCoordinates - file Copy the image reference and pixel size|Alternative to explicit sampling and origin||PixelSpacingOfImage,OriginOfImage
*VolumeSizeXYZ - px Specify the reference image size|Otherwise taken from the image or padded coordinate maxima|||image-derived dimensions|1:
*PixelSpacingOfImage - Å/px Set positive reference sampling by axis|Defaults to image scales or unit scales||ImageForCoordinates
*OriginOfImage - Å Set the three reference translations|Defaults to image origin or zero||ImageForCoordinates
*ModelPixelSize - nm/px Specify a positive model pixel size|Otherwise derived from non-unit X spacing if supplied|||model header pixel size
ZScaleOfModel 1 factor Scale Z for display and geometric measurements|Distinct from reference image sampling
"""

SPECS["tiltxcorr"] = (
    ANGLES
    + """
*InputFile - file Read views for correlation|First positional path
PieceListFile - file Reorder stack sections by piece-list Z|Single piece in X and Y
*OutputFile - file Write relative transforms, patch tracks or warps|Second positional path. Preserve the mode that produced it
*RotationAngle 0 degrees Orient the tilt axis|Counterclockwise from vertical
ReverseOrder - switch Process equal-angle views in reverse|||FindWarpTransforms
*FilterRadius1 0 cycles/px Set lower cutoff for Gaussian filtering|Negative radius sets a dead band before the inverted Gaussian
*FilterRadius2 0 cycles/px Set upper cutoff for Gaussian filtering|Use with FilterSigma2. Frequency range up to Nyquist||||0:0.5
*FilterSigma1 0 cycles/px Suppress low frequencies with an inverted Gaussian|Applied to correlations on the internal sampling grid||||0:
*FilterSigma2 0 cycles/px Set the Gaussian falloff outside the passband|Affects both radius cutoffs||||0:
ExcludeCentralPeak - switch Reject fixed-pattern correlation peaks near zero|Uses a comparison with other local maxima
CentralPeakExclusionCriteria [3,3,1.6] ratio,px,ratio Set strength ratio, central width and relative width thresholds|Autodoc states width 1.5, source initializes 3|ExcludeCentralPeak
*ShiftLimitsXandY - px Bound peak displacement before internal reduction|Ellipse unless rectangular. Without a peak returns zero or the previous cumulative shift||||0:
RectangularLimits - switch Bound the search in a rectangle|Requires explicit shift limits|ShiftLimitsXandY||elliptical search
CorrelationCoefficient - switch Rank candidates by normalized correlation|Evaluates up to ten leading peaks at extra FFT cost
*BordersInXandY [0,0] px Trim both edges of each axis before correlation|Axis-specific bounds take priority||||0:
XMinAndMax - zero-based_px Restrict horizontal extent at zero tilt|Ordered endpoints spanning at least 25 pixels|||X border|0:
YMinAndMax - zero-based_px Restrict vertical extent|Ordered endpoints spanning at least 25 pixels|||Y border|0:
BoundaryModel - file Restrict correlations to model contours|Requires closed boundaries
BoundaryObject - one-based_object Select one object in the boundary model|Default all closed objects|BoundaryModel|||1:
*BinningToApply - factor Reduce the correlation images internally|Automatic reduction targets 1250 px up to factor 4, then increases up to 16 to keep padded area below 4300² px. Explicit reductions through 32|||automatic reduction|1:32
AntialiasFilter - filter_code Select reduction filter|2 Blackman, 3 triangle, 4 Mitchell, 5 Lanczos-2, 6 Lanczos-3. Ignored at bin 1|||ordinary binning|2,3,4,5,6
LeaveTiltAxisShifted - switch Keep the axis at the selected region center|Output is already global and must bypass xftoxg||SearchMagChanges,ScanRotationMaxAndStep,ReferenceFile|relative output
PadsInXandY - px Add symmetric margins before reduction|Default 5% for patches or warps, 10% otherwise||||0:
TapersInXandY - px Taper the edges of each image|Default 10% of the dimensions||||0:
StartingEndingViews - one-based_views Select endpoints for a contiguous range of views|Default entire stack||||1:
*SkipViews - one-based_views Omit views while connecting across gaps|Default none||BreakAtViews||1:
BreakAtViews - one-based_views Restart the alignment chain with identity transforms|Not for tilt-series patch tracking. Allowed for warps||SkipViews,ReferenceFile||1:
CumulativeCorrelation - switch Correlate against previous aligned views|||SearchMagChanges,ScanRotationMaxAndStep,ReferenceFile,SizeOfPatchesXandY
AbsoluteCosineStretch - switch Apply reciprocal cosine stretch before accumulating|Ignored when NoCosineStretch selected|CumulativeCorrelation
NoCosineStretch - switch Suppress stretching in both alignment and accumulation||||AbsoluteCosineStretch
*IterateCorrelations 1 iterations Refine fractional shifts iteratively|Stops when the estimated shift is small or correlation worsens. Source tolerance 0.015 px||||1:6
SearchMagChanges - switch Search for a scale maximizing correlation|No interior peak gives unit scaling||CumulativeCorrelation,LeaveTiltAxisShifted,ScanRotationMaxAndStep,SizeOfPatchesXandY,FindWarpTransforms
ViewsWithMagChanges - one-based_views Choose which views to test for scale changes|All by default|SearchMagChanges|||1:
MagnificationLimits [0.9,1.1] ratio Bound the scale search|Upper must exceed lower by more than 0.01|SearchMagChanges
ScanRotationMaxAndStep - degrees Search over signed rotation angles|Step 0 applies a fixed rotation. Otherwise positive range and step no larger than 2.7 times the range||CumulativeCorrelation,SearchMagChanges,LeaveTiltAxisShifted,SizeOfPatchesXandY,FindWarpTransforms
ReferenceFile - file Align each selected image to a fixed zero-tilt reference|Same dimensions. Unselected views receive identity||CumulativeCorrelation,LeaveTiltAxisShifted,BreakAtViews,SizeOfPatchesXandY,FindWarpTransforms
ReferenceView 1 one-based_view Choose a section in the reference file|Must exist|ReferenceFile|||1:
SecondPeakBoxSize - px Report a secondary peak within a box about the first|Dimensions before binning||||1:
*SizeOfPatchesXandY - px Track local regions of the requested dimensions|Must fit inside the usable trimmed image. Choose at most one of counts, overlaps or seed model||CumulativeCorrelation,SearchMagChanges,ScanRotationMaxAndStep,ReferenceFile|output is a contour model unless finding warps|1:
*NumberOfPatchesXandY - patches Specify a regular patch lattice|Default count derived from overlap|SizeOfPatchesXandY|OverlapOfPatchesXandY,SeedModel||1:
*OverlapOfPatchesXandY [0.33,0.33] fraction Compute patch spacing from overlap|Autodoc declares integers, actual reader uses floats|SizeOfPatchesXandY|NumberOfPatchesXandY,SeedModel||0:0.8
SeedModel - file Track model points instead of a regular grid|Scattered centers|SizeOfPatchesXandY|NumberOfPatchesXandY,OverlapOfPatchesXandY
SeedObject - one-based_object Select a single seed object|Default all scattered-point objects|SeedModel|||1:
LengthAndOverlap - points Partition patch tracks|Default uninterrupted contours. Minimum overlap clipped to 1 through length minus 2|SizeOfPatchesXandY
*PrealignmentTransformFile - file Account for the applied coarse transforms|Supply original geometry when binned or resized
*ImagesAreBinned 1 factor Rescale prealignment translations to the input sampling|Match the images used to derive the transforms||||1:
PixelSize - nm/px Describe unbinned spacing for patch tracking|Help advertises positive sampling but the 5.1.12 tiltxcorr source has no matching option read. No calibration effect established
UnalignedSizeXandY - px Specify raw dimensions if prealignment resized the image|Otherwise uses stack dimensions|PrealignmentTransformFile|||1:
FindWarpTransforms 0 mode Produce section warps from patches|1 separate linear component, −1 keep it, 0 off. At least three patches|SizeOfPatchesXandY|FirstTiltAngle,TiltIncrement,TiltFile,TiltAngles,ReverseOrder|patch model output|0,1,-1
RawAndAlignedPair - one-based_views Find warping between raw and aligned views|Second view index ≥2 and total count at least that index. Original sampling and size|FindWarpTransforms,PrealignmentTransformFile|||2:
AppendToWarpFile - switch Extend a valid warp file for a pair of views|Use a private copy only|RawAndAlignedPair
TestOutput - file Save the prepared image pair and correlation for diagnostics|Grows with every correlated pair
VerboseOutput - switch Print detailed correlation diagnostics
"""
)

SPECS["newstack"] = """
*InputFile - file Specify an input stack|Explicit names precede positional inputs. Multiple entries permitted||FileOfInputs
*OutputFile - file Specify the new stack|Last positional path follows explicit outputs||FileOfOutputs
FileOfInputs - file Read an input count then alternating paths and section selectors|No positional inputs||InputFile,ReverseInputFileOrder
FileOfOutputs - file Read output paths and corresponding plane counts|No positional output||OutputFile
ReverseInputFileOrder - file_count Reverse input file order|0 reverses all, N first N, −N last N. Magnitude cannot exceed input count||FileOfInputs
SplitStartingNumber - index Write one section per numbered file|Supply exactly one output prefix
AppendExtension - suffix Append a suffix to split files|Changes root.nnn to rootnnn.ext|SplitStartingNumber
FormatOfOutputFile - format Select image format|MRC, TIF/TIFF, HDF or JPG/JPEG, upper or lower case. JPEG single image only, lossy execution refused. No HDF evidence in pinned build|||IMOD_OUTPUT_FORMAT
HDFCompressionIndex - level Choose compression for HDF output|Only with HDF support. 0 disabled to 9 maximum|||IMOD_HDF_COMPRESSION|0:9
VolumesToRead - one-based_volumes Choose each HDF input volume|Supply through the last multivolume file. Requires HDF support||||1:
Store3DVolumes - mode Select HDF storage organization|HDF only. −1 stack, 1 new volume, 2 append, 3 append pyramid. Otherwise follows first input. Use a private copy for append||ReplaceSections|default format|-1,1,2,3
ChunkSizesInXYZ - px Set target 3D HDF chunks|Forces volume output. Cannot pair with Store3DVolumes −1. By default inherit first volume or use full planes one at a time||ReplaceSections|output format and volume organization
*UseMdocFiles - switch Carry section metadata through MRC or HDF assembly|Keep image to ZValue associations in output order
RemoveForMdocName - suffix Remove a suffix before finding the original image metadata|For metadata lookup with UseMdocFiles or PixelSizeFromMdoc
AddBackForMdocName - suffix Restore a suffix when resolving the metadata path|After removing the specified suffix|RemoveForMdocName
PixelSizeFromMdoc - switch Set output sampling from the first selected section's PixelSpacing|Only UseMdocFiles also requests metadata output|||image header sampling
*TiltAngleFile - degrees Supply replacement tilts in output section order|One per line. A suffix uses the input basename. Compatible headers required||ReorderByTiltAngle,StripExtraHeader,ReplaceSections|original angles
*ReorderByTiltAngle - mode Sort by angle within each input|Positive ascending, negative descending. ±2 store supplied angles. Requires header angles or AngleFileToReorder and one output||TiltAngleFile,TwoDirectionTiltSeries,BlankOutput,ReplaceSections||-2,-1,1,2
AngleFileToReorder - degrees Supply angles of selected sections before sorting|One per selected image, in input order|ReorderByTiltAngle||header sort angles
NewAngleOutputFile - file Write the sorted angles|Autodoc declares an integer. Reader takes a filename|ReorderByTiltAngle
*SectionsToRead - section_indices Choose ordered sections from each source stack|Default all. Zero-based unless NumberedFromOne. One list per source unless shared||TwoDirectionTiltSeries
SameSectionsToRead - switch Reuse one section list across inputs|Pass just one list|SectionsToRead|TwoDirectionTiltSeries
*NumberedFromOne - switch Use one-based section, transform and distortion lists||||default zero-based indexing
*ExcludeSections - section_indices Remove all occurrences of listed sections|Applied after composing the list. Zero-based unless NumberedFromOne
TwoDirectionTiltSeries - switch Reverse the first of two tilt halves before assembly|Exactly two files||SectionsToRead,SameSectionsToRead,ReorderByTiltAngle
SkipSectionIncrement 1 sections Subsample the selected sequence by a fixed step|Applied to the selected list||||1:
NumberToOutput - sections Assign the number of images per output file|One count per destination||||1:
ReplaceSections - section_indices Replace selected existing sections of a single output|Use a private copy. Match dimensions and existing indices. Zero-based unless NumberedFromOne||Store3DVolumes,ChunkSizesInXYZ,ReorderByTiltAngle,TiltAngleFile
BlankOutput - switch Fill missing requested sections instead of stopping|Creates synthetic sections. Preserve their identity explicitly||ReorderByTiltAngle
*OffsetsInXandY - unbinned_px Shift region centers by X,Y pairs|Positive X moves pixels left. Rounded without transforms or Fourier shifts. Default zero
ApplyOffsetsFirst - switch Shift centers before the main transform|Normally applied after transformation. Fourier reduction already uses original coordinates||FourierReduceByFactor|post-transform shifting
*TransformFile - file Apply linear or warp transforms|One applies to all or choose matching lines. Warp input conflicts with rotate, expand, distortion, phase and FFT resizing
*UseTransformLines - line_indices Choose transform records|Zero-based unless NumberedFromOne. Normally tracks section indices unless one shared transform|TransformFile||section-matched selection
OneTransformPerFile - switch Match one transform to each input file|At least one entry per input. Optional UseTransformLines|TransformFile||per-section mapping
PhaseShiftFFT - switch Apply subpixel translations through Fourier phases|Match input dimensions. Translation-only transforms. May use bin or shrink, or FFT sizing||RotateByAngle,ExpandByFactor,DistortionField,GradientFile,LinearInterpolation,NearestNeighbor|real-space interpolation
*RotateByAngle 0 degrees Rotate after binning and any linear transform|Counterclockwise positive. Near quarter turns can transpose output size. No warps||PhaseShiftFFT,FourierReduceByFactor,FourierExpandByFactor
ExpandByFactor - factor Resample by ordinary interpolation after other transforms|Positive values above 1 enlarge, below 1 reduce. No warps||PhaseShiftFFT,FourierReduceByFactor,FourierExpandByFactor
*ShrinkByFactor - factor Reduce with an antialiasing filter|Greater than 1. Integral when warping. Combining with binning excludes other transforms||FourierReduceByFactor,FourierExpandByFactor
AntialiasFilter - filter_code Choose reduction kernel|1 box, 2 Blackman, 3 triangle, 4 Mitchell, 5 Lanczos-2, 6 Lanczos-3. Default for shrink is 6. Negative uses default. With bin alone, explicit filter switches from simple binning
*BinByFactor 1 factor Reduce images by block averaging|AntialiasFilter changes the method. Parity preserved unless AllowOddEvenChange||FourierReduceByFactor,FourierExpandByFactor||1:
AllowOddEvenChange - switch Permit a change in dimension parity when binning|Applies per axis|BinByFactor||parity correction
FourierReduceByFactor - factor Crop Fourier coefficients to reduce image size|Factor >1, rational denominators 1,2,3,4,5,6,8,10. Use three decimals for thirds or sixths. Shifts only, no warps||FourierExpandByFactor,ApplyOffsetsFirst,RotateByAngle,ExpandByFactor,DistortionField,GradientFile,ShrinkByFactor,BinByFactor,LinearInterpolation,NearestNeighbor|implies PhaseShiftFFT
FourierExpandByFactor - factor Pad Fourier coefficients to enlarge images|Factor >1 and same rational grid as FourierReduceByFactor. Shifts only, no warps||FourierReduceByFactor,RotateByAngle,ExpandByFactor,DistortionField,GradientFile,ShrinkByFactor,BinByFactor,LinearInterpolation,NearestNeighbor|implies PhaseShiftFFT
NoisePadForFFT - switch Pad Fourier images with tapered noise|Otherwise simple taper
DistortionField - file Correct image distortion with a field|No warp transforms. Specify binning if ambiguous||PhaseShiftFFT,FourierReduceByFactor,FourierExpandByFactor
ImagesAreBinned - factor Set current image binning for field calibration|Positive. Required if ambiguous from image size|DistortionField
UseFields - field_indices Select a distortion field for each section|Zero-based unless NumberedFromOne. Defaults to section indices or single field|DistortionField
SubareaOffsetsXandY - unbinned_px Locate each image relative to its distortion field center|Positive X and Y for an upper-right region|DistortionField
GradientFile - file Apply height-dependent magnification and rotation changes|One tilt, percent per μm and degrees per μm per image||PhaseShiftFFT,FourierReduceByFactor,FourierExpandByFactor
*AdjustOrigin - switch Update header origin when resizing or recentering
*LinearInterpolation - switch Interpolate bilinearly instead of cubic sampling|||NearestNeighbor,PhaseShiftFFT,FourierReduceByFactor,FourierExpandByFactor|cubic interpolation
NearestNeighbor - switch Resample at nearest pixel centers|||LinearInterpolation,PhaseShiftFFT,FourierReduceByFactor,FourierExpandByFactor|cubic interpolation
*SizeToOutputInXandY - px Set output dimensions|Otherwise derived from the first image and resizing, transposed for near-quarter rotations||||1:
*ModeToOutput - MRC_mode Set output representation|Default follows first input, except 4-bit becomes byte and floats use 2 unless IMOD_WRITE_FLOATS_16BIT. 12 half float MRC only. Avoid unapproved precision loss||FixRangeIfNeeded||0,1,2,6,12,101
BytesSignedInOutput - switch Store byte output as signed or unsigned|1 signed, 0 unsigned. Read back as 0–255 in IMOD|||WRITE_MODE0_SIGNED|0,1
StripExtraHeader - switch Discard extended headers|Metadata loss. Preserve original header before considering any use||TiltAngleFile
FloatDensities - mode Adjust each section's intensity distribution|1 fill range, 2 match mean and SD, 3 shift mean, 4 shift then rescale with ScaleMinAndMax. May clip extremes||ContrastBlackWhite,MultiplyAndAdd,FixRangeIfNeeded||1,2,3,4
MeanAndStandardDeviation - density Set target mean and positive SD|Only compatible floating mode is 2||ContrastBlackWhite,ScaleMinAndMax,MapFromRange,MultiplyAndAdd,FixRangeIfNeeded|FloatDensities 2
ContrastBlackWhite - display_levels Map display black and white to the output range|Byte output only. Use MapFromRange to specify source levels. Help lists integers while the reader takes floats||FloatDensities,MeanAndStandardDeviation,ScaleMinAndMax,MultiplyAndAdd,FixRangeIfNeeded
ScaleMinAndMax - density Linearly remap input range to specified endpoints|Reverse order for inversion. Compatible with FloatDensities only in mode 4||ContrastBlackWhite,MeanAndStandardDeviation,MultiplyAndAdd,FixRangeIfNeeded
MapFromRange - density Replace input minimum and maximum used for scaling|Use with contrast or scale, without floating||MeanAndStandardDeviation,FloatDensities,FixRangeIfNeeded|source extrema
MultiplyAndAdd - factor,density Multiply then add a constant|One pair shared or one per input||FloatDensities,MeanAndStandardDeviation,ContrastBlackWhite,ScaleMinAndMax,FixRangeIfNeeded
FixRangeIfNeeded - SD,factor Protect a count of SDs and optionally expand low-variance integer data|First value at least 2. One input only, without explicit output mode or other scaling||ModeToOutput,FloatDensities,MeanAndStandardDeviation,ContrastBlackWhite,ScaleMinAndMax,MapFromRange,MultiplyAndAdd
RangeFixingParams [10,1.2] density,factor Set the SD threshold and anticipated two-sided expansion|For transformed integer data|FixRangeIfNeeded
*FillValue - density Set the intensity outside valid input|Normally input edge mean for full images or image mean when chunked
TaperAtFill - px,switch Taper across a fill boundary|Distance 1 selects 0.5% of mean dimension, clamped to 16–127. Second value 0 outside or 1 inside. Entire output must fit in memory
MemoryLimit - MB Limit the native main array|Default varies by physical RAM and operation. Low limits may require chunking and scratch, or prevent FFT and tapering||||1:
TestLimits - float32_elements Exercise chunking with controlled array bounds|Working array then binning array. Native diagnostic||||1:
MaxMegaSections 1 million_sections Allocate capacity for section indices|High settings increase memory||||1:
QuietOutput - switch Suppress file and density summaries
PrintXYSizeAndExit - switch Report predicted dimensions without writing images||||normal stack generation
VerboseOutput 0 mode Print extra diagnostics|1 enabled||||0,1
"""

DOSE = """
*OptimalDoseScaling 1 factor Scale the critical dose in the frequency attenuation model|Positive factor. Multiplied by 0.8 at 200 kV
*CriticalDoseFactors [0.24499,-1.6649,2.8141] e⁻/Å²_for_k_in_Å⁻¹ Set a,b,c in the critical-dose law a × k^b + c|A zero coefficient restores its native default. DC is unattenuated. Else attenuate by exp(−0.5 × ending dose / scaled critical dose)
"""
SPECS["mtffilter"] = (
    DOSE
    + """
*InputFile - file Select image or Fourier data|First positional filename
*OutputFile - file Save the filtered data|Second positional filename. Omitting it rewrites input, so use a private output
StartingAndEndingZ - one-based_sections Select a Z range|Default all. Whole volume required by documented 3D workflow. No FFT input||FilterIn3D||1:
ModeToOutput - MRC_mode Set output representation|Default input mode subject to MRC float setting. No FFT input or in-place writes|OutputFile|||0,1,2,6,12
FilterIn3D - switch Filter a padded volume|Whole volume must fit in memory||StartingAndEndingZ,OneDimensionalFilter,RWeightedFilter,FakeSIRTiterations,TypeOfDoseFile,FixedImageDose|default 2D filtering
OneDimensionalFilter - switch Apply the filter along X only|No FFT input||FilterIn3D,TypeOfDoseFile,FixedImageDose|default 2D filtering
*UnitsForFrequency 0 unit_code Set units for radii and optionally sigmas|0 cycles/px. 1 nm, 2 Å for radii. 3 nm, 4 Å for both. Negate for reciprocal units||||-4,-3,-2,-1,0,1,2,3,4
*LowPassRadiusSigma - cycles/px_unless_converted Apply high-frequency Gaussian roll-off|Radius and sigma. No filter by default||TypeOfDoseFile,FixedImageDose,AmplifierFactorAndPower,DeconvolutionStrength
*HighPassSigma 0 cycles/px_unless_converted Suppress low frequencies with an inverted Gaussian|Zero off. Negative modifies the shape||TypeOfDoseFile,FixedImageDose,AmplifierFactorAndPower,DeconvolutionStrength
FilterRadius1 0 cycles/px_unless_converted Set the lower limit of the passband|Uses low-pass sigma. Negative defines a stop band||TypeOfDoseFile,FixedImageDose,AmplifierFactorAndPower,DeconvolutionStrength
MtfFile - file Use an external modulation transfer curve|Defaults to no inverse MTF||StockCurve,RWeightedFilter,TypeOfDoseFile,FixedImageDose
StockCurve - curve_ID Select an internal modulation transfer curve|Only 1 documented||MtfFile,RWeightedFilter,TypeOfDoseFile,FixedImageDose||1
MaximumInverse 4 factor Bound inverse MTF amplification|Use an external or stock curve
InverseRolloffRadiusSigma [0.12,0.05] cycles/px_unless_converted Taper the inverse correction back to one|Radius then sigma
XScaleFactor 1 factor Rescale the frequency axis of the MTF curve
NoisePadding - switch Extend boundaries with tapered noise
DensityScaleFactor 1 factor Multiply image intensities
RWeightedFilter - switch Apply a one-dimensional ramp along X|No FFT input||FilterIn3D,MtfFile,StockCurve,TypeOfDoseFile,FixedImageDose|OneDimensionalFilter on
FakeSIRTiterations - iterations Generate SIRT-like filter responses|Separate output required for multiple values. In 2D use native X/Z orientation. No FFT input||FilterIn3D||1:999
*PixelSize - nm/px Set sampling for filters in physical units|Positive, normally from header. Required for dose, deconvolution or phase plate geometry|||header spacing
ExpandedByFactor 1 factor Correct sampling for newstack expansion|Positive factor
*Voltage 300 kV Supply beam energy for dose weighting or deconvolution|Only 200 or 300 for dose weighting
*TypeOfDoseFile - format_code Enable weighting from a dose table|1 image dose, 2 prior and image, 3 prior and ending, 4 MDOC or HDF metadata. Match input section order. 2D real-space data only||FixedImageDose,FilterIn3D,OneDimensionalFilter,RWeightedFilter,MtfFile,StockCurve,LowPassRadiusSigma,HighPassSigma,FilterRadius1,AmplifierFactorAndPower,DeconvolutionStrength||1,2,3,4
*DoseWeightingFile - file Supply the ordered exposure history|Required with TypeOfDoseFile unless reading HDF metadata with type 4. Suffix forms derive an MDOC filename|TypeOfDoseFile
*FixedImageDose - e⁻/Å² Weight all views at the same exposure per image|Must be positive. 2D real-space data only||TypeOfDoseFile,FilterIn3D,OneDimensionalFilter,RWeightedFilter,MtfFile,StockCurve,LowPassRadiusSigma,HighPassSigma,FilterRadius1,AmplifierFactorAndPower,DeconvolutionStrength
*InitialDose 0 e⁻/Å² Include pre-exposure dose before the series|Only when accumulating from individual exposures||||0:
*BidirectionalNumViews - views Set the first acquisition block size|Ignored for types 2 and 3, or if type 4 metadata establishes order||||1:
ReversedBidirectional - switch Locate the first exposure block at the stack end|Use for a reversed bidirectional series|BidirectionalNumViews
VerboseOutput 0 mode Report cumulative exposure and filter values|1 enabled||||0,1
DeconvolutionStrength 0 factor Enable and tune low-frequency boosting|Nonzero requires defocus|DefocusInMicrons|LowPassRadiusSigma,HighPassSigma,FilterRadius1,TypeOfDoseFile,FixedImageDose,AmplifierFactorAndPower
SNRFalloff 0.7 factor Set assumed SNR decay with frequency||DeconvolutionStrength
HighPassNyquist 0.02 Nyquist_fraction Set the deconvolution high-pass edge||DeconvolutionStrength
DefocusInMicrons - μm Compute CTF for deconvolution|Positive underfocus|DeconvolutionStrength
PhaseShift 0 degrees Set phase-plate offset for deconvolution||DeconvolutionStrength
SphericalAberration 2.7 mm Set Cs for deconvolution||DeconvolutionStrength
AmplifierFactorAndPower - factor,exponent Apply low-frequency phase-plate amplification|Specify exactly one of CutoffForAmplifier or PhasePlateParameters||DeconvolutionStrength,TypeOfDoseFile,FixedImageDose,LowPassRadiusSigma,HighPassSigma,FilterRadius1
CutoffForAmplifier - cycles/px_unless_converted Enter amplification cutoff directly||AmplifierFactorAndPower|PhasePlateParameters
PhasePlateParameters - nm,kV,mm Derive cutoff from aperture diameter, voltage and focal length|Positive geometry and beam energy|AmplifierFactorAndPower|CutoffForAmplifier
"""
)
SPECS["ctfphaseflip"] = """
*InputStack - file Specify the projections to correct|Required. Verify the alignment, axis and prior correction flag
*OutputFileName - file Write CTF-corrected images|Required
*AngleFile - degrees Provide tilt angles in stack order|Otherwise all treated as zero
*InvertTiltAngles - switch Negate the tilt series for the focus gradient|Match the sign convention used in defocus estimation
*AxisAngle 0 degrees Locate the tilt axis counterclockwise from vertical|Use for raw images. Nonvertical axes with angles require full-image diagonal correction
XAxisTilt 0 degrees Account for specimen rotation about X|Above 0.1° magnitude requires full-image diagonal correction
*DefocusFile - nm Read view ranges, angles and fitted defocus|Required. Positive underfocus. Match tilt-angle convention and astigmatism frame|||per-view phase and cut-on take precedence over constants
OffsetInZ 0 tomogram_px Shift the correction plane in depth|Same sign as Tilt Z SHIFT but in actual, possibly binned pixels
*TransformFile - file Map raw defocus fits into the aligned stack|One linear transform per view. Adjusts astigmatism angle and X center. Without it use aligned-stack fits
*DefocusTol - nm Bound defocus variation within a strip|Required. Fourier and geometry limits can widen strips
MaximumStripWidth - px Cap strip widths|Defaults initially to half the width and adjusts automatically. Diagonal correction requires at least full width|||dynamic width adjustment
*InterpolationWidth - px Set separation between neighboring corrected strips|Required, nonzero. Negative prevents dynamic scaling. Effective spacing must be below half a strip for nonzero tilt
MinimumZeroSpacing 8 Fourier_bins Resolve neighboring CTF zeros around 0.4 cycles/px|Can increase strip width||||3:30
*PixelSize - nm/px Supply positive image sampling|Required. Divided by ExpandedByFactor
*UnbinnedPixelSize - nm/px Supply original positive sampling for translation scaling|Defaults to PixelSize. Ratio rounds to an integer binning of at least 1
ExpandedByFactor 1 factor Account for newstack expansion|Positive divisor of entered PixelSize
*Voltage - kV Set positive beam energy|Required
*SphericalAberration - mm Set Cs|Required. Reader floors at 0.01 mm
*AmplitudeContrast - fraction Set amplitude contrast|Required. Physical range from zero to below one||||0:1
*PhaseShiftInDegrees 0 degrees Set a constant phase-plate shift|Magnitude enters subtractively. Per-view values take precedence||PhasePlateShift
PhasePlateShift 0 radians Set a constant phase-plate shift in radians|Per-view values take precedence||PhaseShiftInDegrees
CutOnFrequency 0 nm⁻¹ Model the low-frequency phase rise|Positive values reference phase at 0.3 nm⁻¹. Per-view values take precedence||||0:
ScaleByCtfPower 0 exponent Apply extra attenuation near CTF zeros|0.25–1 suggested. 0 disables
UseGPU - device Request CUDA correction|0 best or positive one-based device. No CUDA correction qualified in this CPU build|||IMOD_USE_GPU,IMOD_USE_GPU2 supersedes explicit selection|0:
ActionIfGPUFails [0,0] action_code Set separate actions for explicit and environment device requests|Each 0 continue, 1 warn, 2 fail. Require 2 for both on GPU-only jobs||||0:2
*StartingEndingViews - one-based_views Correct a contiguous subset|Default all. Parallel writing uses an initialization pass
TotalViews - one-based_views Declare the full corrected range for parallel chunks|No parallel TIFF output
BoundaryInfoFile - file Describe parallel writing boundaries|Use with chunked correction|TotalViews
SkipCorrectedFlag 0 mode Control the CTF correction marker|1 omit flag, 2 ignore it, 3 both. Must never bypass correction history|||native correction flag handling|0,1,2,3
DebugOutput 0 mode Select diagnostic logging|1 timing or 2 column detail||||0,1,2
"""

SPECS["ctfplotter"] = """
*InputStack - file Read the projection stack for spectrum estimation|Required. Use single aligned stack unless focal-pair mode
OffsetToAdd - density Adjust intensities before computing spectra|Typically zero. Input mode and mean can trigger automatic correction
ConfigFile - file Supply a noise stack or list of noise images|At least two when supplied. Needed in focal-pair mode
*AngleFile - degrees Read tilt angles in stack order|Without this file use SingleTiltAngle or zero||SingleTiltAngle
SingleTiltAngle 0 degrees Use a single projected tilt|Nonzero requires AxisAngle||AngleFile
*InvertTiltAngles - switch Reverse tilt signs during estimation|Propagate the convention to the defocus file and correction
*TiltAngleOffset 0 degrees Offset tilt angles for the spectral fit
*AxisAngle 0 degrees Set signed tilt axis relative to vertical|Supply explicitly for tilted data. Required with nonzero SingleTiltAngle
*DefocusFile - file Write calibrated defocus measurements|Required. Use an independent destination because an existing table may supply prior fits
*PixelSize - nm/px Set positive image sampling|Defaults to isotropic header sampling, checked within 0.001 Å|||header pixel spacing
CropToPixelSize - nm/px Crop high frequencies before fitting|Larger than image sampling to affect fit. Automatically targets 0.105 nm when finer
FitZerosForPhase - switch Estimate phase using fitted CTF zeros|Only when solving phase
*Voltage - kV Set the microscope voltage|Required positive value
*SphericalAberration - mm Enter the microscope Cs|Required. A zero entry is raised slightly||||0:
*AmplitudeContrast 0.07 fraction Set the amplitude component of contrast|Physical range 0 to below 1. 0.07–0.14 typical||||0:1
*PhaseShiftInDegrees 0 degrees Set the expected phase-plate shift|||PhasePlateShift
PhasePlateShift 0 radians Set the expected phase-plate shift in radians|||PhaseShiftInDegrees
PhaseRangeToSearch 120 degrees Set full phase search span|Used when fitting phase
CutOnFrequency 0 nm⁻¹ Account for low-frequency phase attenuation|0 off. Positive values reference phase at 0.3 nm⁻¹||||0:
MaxCutOnToSearch - nm⁻¹ Limit the cut-on search|Default frequency of the first zero
*ViewsToSkip - one-based_views Omit specified projections during fitting|Scope can be limited to astigmatism and phase||||1:
BidirectionalNumViews 0 views Separate groups at the end of the first acquisition block|0 disabled||||0:
SkipOnlyForAstigPhase - switch Restrict view skips or group breaks to higher-order fits|Used with ViewsToSkip or BidirectionalNumViews
*ExpectedDefocus - nm Supply positive underfocus at the axis|Required unless scanning. Defaults to scan midpoint
*ScanDefocusRange - nm Find initial defocus by scanning between limits|Sorted into ascending order. Lower bound 100 nm||||100:
TuneFittingAndSampling - switch Optimize spectrum and fitting settings automatically||||fitting range,spectral crop,PS resolution
AssessTiltAngleOffset - switch Estimate tilt offset near zero by left/right comparisons||||initial angle offset
TestInversionAndExit - degrees Test angle polarity and exit|Help advertises a switch but the reader expects an angle. 0 or angles within ±15 request automatic tilt. Reports 1 correct, −1 invert, 0 inconclusive|||normal fitting
~FocalPairDefocusOffset - nm Estimate from two aligned stacks at a known focus difference|Autodoc questions compatibility since 2018. Requires matching angles and suffixes _1 and _2|ConfigFile
*AngleRange - degrees Bound the angular extent of the fit|Full range for automatic fitting unless restricted
*AutoFitRangeAndStep [0,0] degrees Set window and step for automatic fitting|Headless default 0,0 fits individual views. Zero step ignores the window
FitMoreViewsAboveAngle [3,45] views,degrees Increase grouping at high tilt|Applies only if the requested count exceeds the regular group size
UseExpectedDefForAuto - switch Initialize automatic fits with expected focus||||focus carried over from previous angle
*FrequencyRangeToFit - cycles/px_or_Å Set the fitting band|Values above 1.1 are periods in Å. Lower ≥0.01, upper ≤0.48, separation ≥0.03 cycles/px. Negative endpoint uses default||ExtraZerosToFit
ExtraZerosToFit 1.5 zero_intervals Extend the fit relative to the first inter-zero spacing|||FrequencyRangeToFit||-0.5:
AutoTruncateAndWeight 0 mode Trim low-correlation regions and reduce their influence|1 adaptive, 0 off. Mode 3 adds experimental amplitude weighting per ctfplotter.adoc:488 and is deferred||||0,1
VaryExponentInFit - switch Vary the CTF exponent in the fitted curve
BaselineFittingOrder 4 degree Fit a polynomial spectral baseline|Can decrease to 1 if the first zero is at or above 0.25 cycles/px||||0:4
*FindAstigPhaseCuton [0,0,0] switch Fit astigmatism, phase and cut-on respectively|Three binary selectors, use cut-on with phase search||SearchAstigmatism,SearchPhaseShift,SearchCutonFrequency||0:1
*SearchAstigmatism - switch Estimate astigmatism|||FindAstigPhaseCuton
*SearchPhaseShift - switch Estimate the phase shift|||FindAstigPhaseCuton
SearchCutonFrequency - switch Estimate the cut-on during phase fitting||SearchPhaseShift|FindAstigPhaseCuton
MinViewsAstigAndPhase [5,1] views Set minimum group sizes for astigmatism and phase|||||1:
*SaveAndExit true switch Save the automatic fit and stop|Forced in the supplemental SKIP_QT build|||headless build sets this without a flag
!SavePNGsOfGraphs - rows Save diagnostic graphs at a row interval|Requires Qt and display. Unavailable in the headless build||SaveTIFFsOfGraphs||1:
!SaveTIFFsOfGraphs - rows Save diagnostic TIFF graphs at a row interval|Requires Qt and display. Unavailable in the headless build||SavePNGsOfGraphs||1:
!SnapshotFilename - file Name the graph of a single-image fit|Requires Qt and one graph format. Unavailable in the headless build
*PSResolution 101 samples Control the frequency sampling through Nyquist|Clamped by the native reader||||101:501
*TileSize 256 px Set the width of square analysis tiles|Must fit the input image||||1:
*DefocusTol 50 nm Set the focus span for strip grouping|Autodoc I but source uses float||||0:
LeftDefTol 2000 nm Bound defocus variation to the left of center|||||0:
RightDefTol 2000 nm Bound defocus variation to the right of center|||||0:
MaxCacheSize - MB Limit cached Fourier tiles and spectra|Derived from host memory. Documented fallback 1000 MB||||1:
HyperResolutionFactor 20 factor Increase sampling of cached spectra relative to the final curve|||||2:40
NumberOfSectors 36 sectors Subdivide the half-plane for directional fits|Default 5° sectors||||12:45
WedgeRangeAndInterval - degrees Set angular width and stride for directional spectra|Default width 90°, step one sector. Width ≤120°, use sector multiples
MaximumAstigmatism 1.2 μm Set the astigmatism scale for wedge fitting|Positive. Different unit from ExpectedDefocus
*IgnoreInfoFile - switch Skip the previous local ctfplotter.info|Isolate the working and home directories to prevent stored settings affecting results|||local fitting preferences
!HideAngleTestAndOffset - switch Change dialog layout|Qt interface outside the headless build
!ChangeColors - switch Switch graph colors|Qt interface outside the headless build
!ShowLegacyFitting - switch Expose earlier interactive fitting methods|Qt interface outside the headless build
DumpWedgeSpectra - indices Print selected spectra|Wedge numbers or −1 and −2 for alternate spectra
DebugLevel 1 level Select diagnostic verbosity|3 most detailed||||0:3
"""

SPECS["beadtrack"] = (
    ANGLES
    + """
*InputSeedModel - file Start from a supplied fiducial model|Required. No duplicate observations on one view of a contour
*OutputModel - file Write the tracked contours|Required
*ImageFile - file Read the matching tilt series|Required
PieceListFile - file Describe tiles or out-of-order sections
*PrealignTransformFile - file Account for preliminary alignment and filled borders|One transform per view. Declare the working binning
*XYZOutputFile - file Export fitted coordinates and mean errors
ElongationOutputFile - file Export bead profiles and residual measurements
*ImagesAreBinned 1 factor Specify prior image reduction for size conversion|Scale diameters, boxes and seed-shift estimates to the tracking grid||||1:
*PixelSize - nm/px Declare positive unbinned sampling|Required with LowPassCutoffInverseNm
*SkipViews - one-based_views Exclude views from tracking|Otherwise use the whole series||||1:
*RotationAngle 0 degrees Locate the tilt axis counterclockwise relative to Y
SeparateGroup - one-based_views Separate groups during automatic mapping|A single end group signals bidirectional acquisition||||1:
*TiltDefaultGrouping - views Choose tilt grouping size|Required by the group reader||||1:
TiltNondefaultGroup - views Override tilt group size for a range|First, last and size|TiltDefaultGrouping||tilt grouping in the selected range
*MagDefaultGrouping - views Choose magnification grouping size|Required by the group reader||||1:
MagNondefaultGroup - views Override magnification group size for a range|First, last and size|MagDefaultGrouping||magnification grouping in the selected range
RotDefaultGrouping 1 views Choose rotation grouping size|||||1:
RotNondefaultGroup - views Override rotation group size for a range|First, last and size|RotDefaultGrouping||rotation grouping in the selected range
MinViewsForTiltalign 4 views Start fitting geometry after this many usable views|Above total disables alignment during tracking||||1:
*CentroidRadius - unbinned_px Set the centroid radius instead of diameter|Supply this or BeadDiameter. Diameter derived as max(2,2r−3) then scaled||BeadDiameter
*BeadDiameter - unbinned_px Specify the original marker diameter|Positive. Required unless CentroidRadius given||CentroidRadius
MedianForCentroid - switch Estimate surrounding intensity from the median||||mean background
*LightBeads - switch Track high-intensity markers against darker backgrounds|Default assumes dark markers
*FillGaps - switch Revisit gaps already present in the seed tracks
MaxGapSize 5 views Limit length of a missing run created during tracking|||||0:
ShiftsNearZeroTilt - unbinned_px Predict displacement toward the next higher section at low tilt|One or two X,Y pairs. Intended for beads observed once. Supply indexed near-zero limits explicitly
MinTiltRangeToFindAxis 10 degrees Require this angular span to solve the axis|||||0:
MinTiltRangeToFindAngles 20 degrees Require this angular span to refine tilt angles|||||0:
*BoxSizeXandY - unbinned_px Set the horizontal and vertical search dimensions|Required. Binning and diameter determine effective box size||||1:
*RoundsOfTracking 1 rounds Alternate tracking direction on successive passes|Odd from lower tilts, even from higher tilts||||1:
MaxViewsInAlign 0 views Restrict fitting to a local angular neighborhood|0 unrestricted, at least half of views suggested||||0:
RestrictViewsOnRound 0 round Apply a local view limit on one round only|0 no round restriction|MaxViewsInAlign|||0:
UnsplitFirstRound - switch Use the earlier seed-to-first-to-last order|Default splits the first round between low and high sides
InitialBidirectionalViews 6 views Track around the bidirectional transition first|0 disables. Used for one separate group at an end||||0:
*LocalAreaTracking - switch Track overlapping subareas from the center outward|Distinct from fitting local transforms in tiltalign
*LocalAreaTargetSize 1000 px Adjust the initial size of the tracking regions|Modified to satisfy bead population constraints|LocalAreaTracking|||1:
*MinBeadsInArea 8 beads Require this many markers in each region|Regions can grow to reach this threshold|LocalAreaTracking|||1:
MaxBeadsInArea 1000 beads Aim to keep marker populations under this count|Help reports 500 but the reader initializes 1000|LocalAreaTracking|||1:
MinOverlapBeads 3 beads Share markers with already tracked regions|After first region|LocalAreaTracking|||0:
TrackObjectsTogether - switch Fit multiple model objects together|Without local areas objects normally tracked separately. Joint for two views or fewer
MaxBeadsToAverage 4 views Update bead appearance over a sliding window|||||1:
LowPassCutoffInverseNm - nm⁻¹ Limit signal bandwidth before tracking|Requires positive calibrated sampling|PixelSize
*SobelFilterCentering - switch Refine centers by matching filtered edges
KernelSigmaForSobel 0.5 px Set absolute smoothing width before edge detection||SobelFilterCentering|ScalableSigmaForSobel
ScalableSigmaForSobel - diameter_fraction Set smoothing relative to bead diameter||SobelFilterCentering|KernelSigmaForSobel
AverageBeadsForSobel 50 bead_images Target reference population for edge matching|Uses a model if fewer than half are available|SobelFilterCentering|||1:
InterpolationType - mode Select Sobel reference resampling|−1 antialias, 0 cubic, 1 linear. Default cubic through sigma 1.49 px, then linear|SobelFilterCentering|||-1,0,1
PositionTrialDiamFrac 1 diameter_fraction Compare projected and extrapolated candidates above this separation
MinDiamForParamScaling 0 binned_px Scale distance criteria with binning down to a diameter threshold|When specified use unbinned distances for rescue, postfit and deletion criteria|||legacy binned distance units
PointsToFitMaxAndMin [7,3] positions Limit extrapolation history|Maximum followed by minimum
DensityRescueFractionAndSD [0.6,1] fraction,SD Trigger a renewed search based on intensity|Fraction of average and SD below average
DistanceRescueCriterion 10 px Trigger a renewed search based on distance|Binned unless MinDiamForParamScaling entered
RescueRelaxationDensityAndDistance [0.7,0.9] factor Adjust density thresholds for intensity and displacement rescues
PostFitRescueResidual 2.5 px Set the post-fit threshold for dropping a point|Binned unless MinDiamForParamScaling entered
DensityRelaxationPostFit 0.9 factor Adjust density threshold after the preliminary fit
MaxRescueDistance 2.5 px Limit second-pass deviation from the predicted position|Binned unless MinDiamForParamScaling entered
ResidualsToAnalyzeMaxAndMin [9,5] changes Set the longest and shortest residual-change histories
DeletionCriterionMinAndSD [0.04,2] px,SD Require absolute and relative error changes for deletion|Binned unless MinDiamForParamScaling entered
SetIndexedParameter - index,value Supply pairs of secondary rejection and rescue thresholds|Integer settings −1 to −5 respectively control residual and density neighborhoods, bidirectional span and two near-zero limits (defaults 4,3,0 and documented 2,2 with no explicit initialization found for the last two). Floating indices 1–7 control elongation and background thresholds (1.2,1.35,1.5,1.3,0.2,8,1). Indices 8–13 control rescue cutoffs in normalized deviations (8,3,5,0,1.5,2). Indices 14–17 set tilt scaling threshold in degrees, edge and gap diameter fractions and bidirectional multiplier (1.5,0.1,0,1.5)
BoxOutputFile - path Write diagnostic correlation images with this prefix
SnapshotViews - one-based_views Save intermediate models at selected projections|||||1:
SaveAllPointsAreaRound - indices Preserve every tested position for an area or object and round|Creates additional objects
"""
)
SPECS["alignframes"] = (
    DOSE
    + """
*InputFile - file Provide image frames for correlation and summation|Repeated files precede positional inputs. Alternatively obtain names from an mdoc or list||ListOfInputFiles
*OutputImageFile - file Write aligned frame sums|Required unless omitting sums. Last positional argument if unnamed||NoSumsOutput
ListOfInputFiles - file Read ordered image filenames from a list|One file per line. No positional inputs||InputFile
BreakFramesIntoSets - frames Group consecutive frames for summation|At least two, distributes remainder over initial sets. No mdoc-derived filenames or subset of single-frame files||SavedFrameListFile,AssessWithFrames,ReverseOrder||2:
SavedFrameListFile - file Identify saved frame numbers from a continuous tilt exposure|Single input with one record per frame. Negative values denote skipped edge frames||BreakFramesIntoSets,StartingEndingFrames,AssessWithFrames
MaxGapWithinFrameSet 0 frames Tolerate missing numbers within an exposure||SavedFrameListFile|||0:
SkipFileChecks - switch Bypass initial size and mode checks|Single-frame inputs only|BreakFramesIntoSets
CorrespondingStack - file Copy titles and extended headers from a stack of matching sums|||MetadataFile
*MetadataFile - file Supply per-exposure metadata and optional frame filenames|One section per set. Uses SubFramePath basenames when inputs omitted. Special FrameSet layout for continuous tilt||CorrespondingStack
PathToFramesInMdoc - directory Resolve mdoc-derived frame names in this directory|Defaults to working directory|MetadataFile||SubFramePath directories
IgnoreZvaluesInMdoc - switch Process records in file order|Ordinarily Z indices start at zero|MetadataFile|ReorderByTiltAngle|mdoc Z order and default tilt sorting
AdjustAndWriteMdoc - switch Write an updated mdoc reflecting output order and sampling|Incomplete when selecting a limited range of sets|MetadataFile|RangeOfSetsToDo
*ReorderByTiltAngle 1 order Sort by increasing or decreasing tilt|0 preserve, ±1 increasing or decreasing unless already monotone, ±2 force desired order. Defaults to 0 with IgnoreZvaluesInMdoc||IgnoreZvaluesInMdoc|input order|-2,-1,0,1,2
*PixelSize - nm/px Set input sampling for calibration|Positive. EER uses pixels of the rendered frame grid|||header,corresponding stack,mdoc
*EERSuperResZSumPadding [1,10,-1] level,frames,padding Render EER events at the requested scale and grouping|Levels 0/1/2 for 1×/2×/4× subject to reader capability. Positive group size or negative group count. −1 selects padding 20 with antialiasing below 4× and 1 otherwise|||IMOD_DFLT_EER_SUPER_RES,IMOD_DFLT_EER_Z_SUMMING
*ReadEERWithAntialiasing 1 filter Select EER event spreading|0 off, 1 Lanczos 2, 2 Mitchell||||0,1,2
SuperGainFactorFile - file Compensate super-resolution gain bias for EER|Requires compatible gain calibration
*AlignAndSumBinning [-1,1] factors Set alignment reduction and output reduction separately|1–16. Negative alignment selects among 2,3,4,6,8 using TargetAlignSize. TestBinnings supersedes alignment entry
TargetAlignSize 1250 px Choose the closest default alignment size|For K3-like dimensions native code increases the omitted target by 25%||||64:
*StartingEndingFrames - one-based_frames Select an inclusive frame interval|Default all. First must exist in each movie. No combined single-frame inputs||SavedFrameListFile||1:
PartialFrameThresholds - relative_mean Drop weak initial and final frames relative to the middle frame|Two fractions strictly between 0 and 1|SavedFrameListFile
DriftLimitDistAndNumber - px,frames_or_fraction Refit after omitting initial frames above a drift threshold|Positive distance then count or fraction strictly between 0 and 0.5. Incompatible with multiple test binnings
~RangeOfSetsToDo - one-based_sets Restrict analysis to a contiguous interval after sorting|Test only. Native documentation warns that adjusted metadata will be wrong||DropAndReplacementDoses,DropSetIfMeanBelow,AdjustAndWriteMdoc||1:
DropAndReplacementDoses - e⁻/Å² Drop sets below a dose threshold and assign replacement exposure|Filenames from mdoc. Replacement above 0.01 recomputes prior exposure with at least the replacement dose for dropped sets|MetadataFile|RangeOfSetsToDo,DropSetIfMeanBelow|PriorRecordDose when recomputing
DropSetIfMeanBelow - density Omit sets with low mdoc means|Filenames and MinMaxMean records from mdoc|MetadataFile|RangeOfSetsToDo,DropAndReplacementDoses
*ModeToOutput - MRC_mode Set the numerical representation of sums|Defaults follow input, byte promoted to short, or corresponding stack and float-mode environment||||0,1,2,6,12
*ScalingOfSum 1 factor Multiply summed values|Output reduction also multiplies by squared reduction. Automatic scaling of gain-corrected counts when omitted||TotalScalingOfData,MeanAndSDtoScaleTo
TotalScalingOfData - factor Request cumulative scaling including title-reported factors|Gain-corrected byte or 4-bit data may default to 30 or 32 for K3 if output is not float32||ScalingOfSum,MeanAndSDtoScaleTo
MeanAndSDtoScaleTo - density Set the output mean and SD per sum|SD 0 changes mean only||ScalingOfSum,TotalScalingOfData
*SumRotationAndFlip - operation Reorient output sums|0–3 quarter-turns counterclockwise, add 4 to reflect about Y first. −1 reads header or EER orientation. Defaults may depend on gain settings||||-1:7
TiltAngleFile - degrees Provide tilt angles in set order|At least one line per set. Optional relative frame limits with a saved frame list|||angles from mdoc or corresponding stack
AxisRotationAngle - degrees Write tilt-axis angle positive counterclockwise from Y||||axis from mdoc or corresponding stack
*TransformExtension - suffix Write alignment transforms using a chosen extension|Translations in columns 5 and 6
FRCOutputFile - file Record Fourier ring correlations of even and odd sums|Requires sum buffers and adequate device memory||NoSumsOutput
RingSpacingForFRC 0.005 cycles/output_px Set FRC ring interval|Positive. Native buffers accommodate 510 rings
*EvenAndOddSumOutput 0 mode Save additional even and odd sums|Zero-based parity. 0 off, 1 ordinary naming, 2 dual-axis naming||NoSumsOutput||0,1,2
LinesOfAlignSummary 2 lines Choose summary detail|Absolute value 1–3. Negative omits initial saved-frame shifts||||-3,-2,-1,1,2,3
*PlottableShiftFile - unbinned_px Save raw and smoothed shift trajectories
NoSumsOutput - switch Compute shifts without forming sums|||OutputImageFile,EvenAndOddSumOutput,FRCOutputFile,FixedFrameDoses,FixedTotalDose,TypeOfDoseFile,UnweightedOutputFile
RefAndDefectFromTitles - switch Retrieve gain and defect metadata from titles or EER tags|Requires accessible references. Explicit gain, defect and orientation take precedence
*GainReferenceFile - file Supply a floating-point gain normalized near one|Match frame dimensions. TIFF gain or EER input permits 2× or 4× smaller gain|||embedded gain,title gain
*RotationAndFlip 0 operation Orient gain to match the frames|0–3 CCW quarter-turns, add 4 to reflect about Y before rotation. −1 reads title, −2 also requests automatic sum orientation unless set. EER ignores negative values|||title gain orientation|-2:7
*DarkReferenceFile - file Subtract a dark image before applying gain
*CameraDefectFile - file Apply a camera defect map|Check automatic coordinate scaling against detector sampling|||embedded TIFF defects,title defect file
DoubleDefectCoords - switch Double unscaled defect positions||||automatic defect scaling
ImagesAreBinned - factor Indicate binning for defect correction|Defaults to inferred geometry
TruncateAbove 0 counts_or_SD Replace abnormally high values with the surrounding mean|Positive absolute limit or negative SD count. 0 off
*PairwiseFrames 7 frames_or_groups Choose the correlation window|0 cumulative, −1 all, −2 to −4 fractional subsets with at least seven. Reader caps window at 100||||-4:100
ReverseOrder - switch Start alignment at the last frame|Unavailable with automatic tilt splitting||BreakFramesIntoSets
*ShiftLimit 20 unbinned_px Bound the peak search around the predicted displacement|||||0:
*GroupSize 1 frames Sum groups before correlation|Block grouping may assign a single shift to several frames||||1:
*FilterRadius2 0.06 cycles/input_px Set high-frequency correlation cutoff before binning|Positive. Defines scaling of FilterSigma2
VaryFilter - cycles/input_px Test several high-frequency cutoffs|Up to six per binning. Multiple filters require pairwise alignment|||single FilterRadius2
UseHybridShifts - switch Use shifts from each fit's best filter||VaryFilter||global filter choice
*RefineAlignment 0 iterations Refine pairwise shifts against leave-one-out sums|Zero disables||||0:
RefineWithGroupSums - switch Keep grouped images during refinement||RefineAlignment,GroupSize
StopIterationsAtShift 0.1 px Stop refining at a small maximum change||RefineAlignment
RefineRadius2 - cycles/input_px Select the refinement filter cutoff|Normally inherited from alignment|RefineAlignment||alignment filter during refinement
MinForSplineSmoothing 20 frames Smooth trajectories above a minimum population|0 disables. Documentation recommends at least 10. Explicit entries require verification because the reader uses the PIP return status as enable flag||||0:
UseGPU - device Request GPU computation when available|0 best, positive one-based selection. May fall back to CPU or defer summation. CPU build here||||0:
MemoryLimitGB - GiB_or_negative_fraction Bound host and optionally GPU memory|Host defaults to 75% below 16 GiB, 50% above 24 GiB and 12 GiB otherwise. Device default 85%. Negative fractions from −0.95 to −0.05 or at least 0.05 GiB. Low memory can force a second pass
*TypeOfDoseFile - format Enable file-driven dose weighting|1 dose, 2 prior and dose, 3 prior and ending, 4 mdoc, 5 frame dose and count pairs. Require DoseWeightingFile except type 4 using MetadataFile||FixedTotalDose,FixedFrameDoses,NoSumsOutput||1,2,3,4,5
*DoseWeightingFile - file Read exposure data in original image order|One record per set. For type 4 use this or MetadataFile, never both|TypeOfDoseFile
*FixedTotalDose - e⁻/Å² Set constant total exposure per frame set|Positive. Enables weighting||TypeOfDoseFile,FixedFrameDoses,NoSumsOutput|mdoc total exposure
*FixedFrameDoses - e⁻/Å²,frames Specify dose and frame-count pairs for every set|Counts positive integral and sum to set length. Help declares scalar, reader parses a sequence||TypeOfDoseFile,FixedTotalDose,NoSumsOutput
*InitialPriorDose 0 e⁻/Å² Add initial exposure to prior dose for each set
*BidirectionalNumViews 0 views Account for reversed acquisition of the initial group|0 disabled. Ignored for explicit prior doses (types 2 and 3)||||0:
*DoseAccumulates - mode Choose cumulative exposure history|0 independent, 1 accumulated, 2 accumulated using full mdoc history even when subsetting a dose file. Default accumulates for stack, tilt, saved list or metadata tilt variation over 1°|||inferred acquisition type|0,1,2
*NormalizeDoseWeighting - switch Normalize weights within each set for later inter-view weighting|Changes frequency response even in single-particle frames
*Voltage 300 kV Select beam energy for dose weighting|||||200,300
*UnweightedOutputFile - file Save unweighted sums alongside weighted sums|Requires dose weighting||NoSumsOutput
TestBinnings - factors Repeat alignment at different reductions|At most six. Costs extra reads. Multiple values incompatible with drift rejection|||alignment bin of AlignAndSumBinning|1:16
AssessWithFrames - one-based_frames Choose a frame interval for testing filters or binning|Default all. Requires pairwise alignment and enough memory||BreakFramesIntoSets,SavedFrameListFile||1:
GoodEnoughError 0 px Stop testing once combined residual is low enough||TestBinnings
MaxResidualWeight 0.1 factor Weight peak residual in the combined error
TrimFraction 0.02 fraction Trim each image edge before correlation
TaperFraction 0.1 fraction Taper correlation image edges|Setting both trim and taper to zero changes the FFT path
AntialiasFilter 4 filter Control image reduction when trimming or tapering|1 simple binning, 4 Mitchell||||1:6
FilterRadius1 0 cycles/px Set the low-frequency correlation cutoff|Negative values create an inner stop band
FilterSigma1 0.03 cycles/reduced_px Set the inverted Gaussian width at low frequency
FilterSigma2 0.0086 cycles/input_px Set Gaussian rolloff width before binning
KFactorForFits 4.5 factor Control outlier suppression in pairwise fitting|Smaller downweights more outliers
DebugOutput 0 flags Select diagnostic output|Sum 1 basic or 2 verbose, 10 timing, 100 initial and 1000 refined correlations, 10000 half sums
FlagsForGPU 0 flags Assign preprocessing work to a CUDA device|Sum 1 padding, 10 reduction, 100 stack with both prior stages, 1000 preprocessing with either, plus 10000 times the stack limit. CPU build here|UseGPU
!ShrMemTest - switch Delegate frame alignment through shared memory|Requires a special Windows binary unavailable on this target
"""
)

SOURCES["tiltalign"] += [
    "flib/tiltalign/input_model.cpp",
    "flib/tiltalign/map_vars.cpp",
]
EXTRA_SOURCES = {
    "pysrc/pip.py",
    "libcfshr/parse_params.c",
    "manpages/pip.man",
    "manpages/tilt.preman",
    "manpages/newstack.preman",
    "ctfplotter/myapp.h",
    "libcfshr/filtxcorr.c",
    "mrc/framealign.h",
    "mrc/alignframes.h",
}
SUPPLEMENT = {
    "alignlog": "853f349c2dd22bc58ea381d6c900e902e0b333d81c244e7f820238285b5d998c",
    "beadtrack": "fdf046f4f61345c91349c5974b8ff203e2eb43badd22165f18a10b00e5109989",
    "ctfphaseflip": "ec26ed71e5fa822680f2f36e40d5c811ec325a130c732d0e264d7d6e319abcd6",
    "ctfplotter": "6f0e697508a30f780fd61579f6bcd88345158d204c4f32e4325761bd3471f0f2",
    "mtffilter": "7343464194efb3e3142b53a46dc6f0f52edffb93fea2a651fa0a905361c55247",
}
# Explicit discrepancies between the PIP declarations and the application
# readers. The label describes the numerical or file input the reader needs.
# Mapping to PIP and successful delivery remain separate checks.
READER_TYPES = {
    ("ctfplotter", "DefocusTol"): "F",
    ("ctfplotter", "TestInversionAndExit"): "F",
    ("newstack", "ContrastBlackWhite"): "FP",
    ("alignframes", "FixedFrameDoses"): "FA",
    ("tilt", "MinMaxMean"): "FT",
    ("tilt", "BorderForSuperSample"): "I",
    ("tiltxcorr", "OverlapOfPatchesXandY"): "FP",
    ("tiltalign", "FractionToLeaveOut"): "F",
    ("tiltalign", "CVCoverageTargetOrFactor"): "F",
    ("tiltalign", "CVMinAndMaxCoverageFactor"): "FP",
    ("xftoxg", "KFactorScaling"): "F",
    ("newstack", "NewAngleOutputFile"): "FN",
}


def checked_bytes(path: Path, sha: str) -> bytes:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Reference drift at {path}")
    return raw


def checked(path: Path, sha: str) -> str:
    return checked_bytes(path, sha).decode()


def baseline() -> dict[str, Any]:
    return dict(
        json.loads(
            checked(
                H0 / "geometry-index.json",
                "3bfb3c8b0f4d8a6852bcb7e06375bd6404734780e88bb9b635e73bad04090fae",
            )
        )
    )


def controls(index: dict[str, Any]) -> dict[tuple[str, str], list[str]]:
    """Attach observed switches and stdin keys without distributing command files."""
    observed: dict[tuple[str, str], list[str]] = defaultdict(list)
    mixed = json.loads(
        checked(
            H0 / "mixed-index.json",
            "59e330ceae99a6079ca0b20a203fefe13524b1e59223484a8639ee0fd727f59f",
        )
    )
    if mixed["options"] != index["options"]:
        raise ValueError("H0 option tables differ")
    for study, records, native_sha in (
        (
            "geometry",
            index,
            "ede4160f0d9c96fe2ea10c4e7decf713cc130adb6caca5b906696ae3b1e4e195",
        ),
        (
            "mixed",
            mixed,
            "9fa6aed18cd8c353ba896505b059d41b96e43b9b85ff9741e06149884d57f035",
        ),
    ):
        for n, execution in enumerate(records["executions"]):
            for switch in execution["switches"]:
                tool = switch["tool"]
                if tool not in SOURCES:
                    continue
                name = switch["option"] or switch["spelling"]
                ref = f"H0/{study}-index.json:executions[{n}]"
                if ref not in observed[tool, name]:
                    observed[tool, name].append(ref)
        with zipfile.ZipFile(
            BytesIO(checked_bytes(H0 / study / "native-text.zip", native_sha))
        ) as archive:
            for path in sorted(archive.namelist()):
                if path.endswith("/tilt.in"):
                    tool = "tilt"
                elif path.endswith("/fit.in"):
                    tool = "tiltalign"
                else:
                    continue
                for number, line in enumerate(
                    archive.read(path).decode().splitlines(), 1
                ):
                    name = line.split()[0]
                    ref = f"H0/{study}/native-text.zip:*/{Path(path).name}:{number}"
                    if ref not in observed[tool, name]:
                        observed[tool, name].append(ref)
    for name in (
        "InputFile",
        "OutputImageFile",
        "AlignAndSumBinning",
        "ModeToOutput",
        "PixelSize",
    ):
        observed["alignframes", name].append("stage-4/G0/README.md:19")
    for name in ("InputFile", "OutputFile", "OpenContours", "ImageForCoordinates"):
        observed["point2model", name].append("wedgetomo/alignment.py:56 (P1)")
    return observed


def refs(
    tool: str, index: dict[str, Any], imod: Path, source: Path
) -> dict[str, dict[str, Any]]:
    """Match every observed spelling, including short abbreviations, to one Autodoc field."""
    docs = checked(imod / f"autodoc/{tool}.adoc", index["sources"][f"IMOD/{tool}.adoc"])
    if tool in SUPPLEMENT:
        label = f"stage-6/6A/help/{tool}.txt"
        help_text = checked(ROOT / "evidence" / label, SUPPLEMENT[tool])
    else:
        label = f"IMOD/{tool}.txt"
        help_text = checked(H0 / f"help/{tool}.txt", index["sources"][label])
    options: dict[str, dict[str, Any]] = {}
    for n, line in enumerate(help_text.splitlines(), 1):
        if line.startswith(" -"):
            *aliases, name = re.findall(r"-(\w+)", line)
            options[name] = dict(aliases=aliases, evidence=[f"{label}:{n}"])
    indexed = {
        o["option"]: o
        for o in index["options"]
        if o["package"] == "IMOD" and o["tool"] == tool
    }
    if options.keys() != indexed.keys():
        raise ValueError(
            f"Reconcile new help for {tool}: {options.keys() ^ indexed.keys()}"
        )
    source_refs: dict[str, str] = {}
    for file in SOURCES[tool]:
        for n, line in enumerate(
            (source / file).read_text(errors="replace").splitlines(), 1
        ):
            if "pipget" in line.lower() or "pipnumber" in line.lower():
                for key in re.findall(r"""["'](\w+)["']""", line):
                    source_refs.setdefault(key, f"{file}:{n}")
    for field in re.finditer(r"^\[Field = ([^\]]+)\]([\s\S]+?)(?=^\[|\Z)", docs, re.M):
        name = field[1].strip()
        kind = re.search(r"^type *= *(\w+)", field[2], re.M)
        alias = re.search(r"^short *= *(\w+)", field[2], re.M)
        if kind is None:
            raise ValueError(f"No type for {tool}.{name}")
        row = options[name]
        if alias and alias[1] not in row["aliases"]:
            raise ValueError(f"Unmatched alias {alias[1]} of {tool}.{name}")
        if not set(indexed[name]["aliases"]) <= set(row["aliases"]):
            raise ValueError(f"H0 alias drift {tool}.{name}")
        line_num = docs[: field.start()].count("\n") + 1
        row["evidence"].insert(0, f"IMOD/{tool}.adoc:{line_num}")
        if name in source_refs:
            row["evidence"].append(source_refs[name])
        if tool == "tilt" and name == "EXCLUDELIST2":
            row["aliases"] += ["EXCLUDE", "EXCLUDELIST"]
        native = READER_TYPES.get((tool, name), kind[1])
        code = native.removesuffix("M")
        row["kind"] = PIP[code]
        row["repeatable"] = native.endswith("M")
        if code in ("IP", "FP", "IT", "FT"):
            row["arity"] = 2 if code.endswith("P") else 3
        row["roles"] = indexed[name]["roles"]
    options["StandardInput"] = dict(
        kind="flag",
        aliases=["StandardInput"[:n] for n in range(1, len("StandardInput"))],
        roles=["configuration"],
        evidence=[
            "manpages/pip.man:33-69",
            "pysrc/pip.py:296" if tool == "alignlog" else "libcfshr/parse_params.c:527",
        ],
    )
    return options


def annotation(spec: str, row: dict[str, Any]) -> None:
    head, *fields = spec.split("|")
    raw, token, units, summary = head.split(maxsplit=3)
    if len(fields) > 5:
        raise ValueError(spec)
    limits, deps, excludes, overrides, bounds = fields + [""] * (5 - len(fields))
    row.update(
        summary=summary,
        units=units.replace("_", " "),
        coverage=COVERAGE.get(raw[0], "advanced"),
    )
    row["default"] = (
        json.loads(token)
        if token != "-"
        else False
        if row["kind"] in {"flag", "bool"}
        else None
    )
    if row["default"] is None:
        limits = ("No fixed default. " + limits).rstrip()
    row["limits"] = limits or (
        "Omit or enable"
        if row["kind"] in {"flag", "bool"}
        else "No additional documented bound"
    )
    row["dependencies"] = deps.split(",") if deps else []
    row["exclusions"] = excludes.split(",") if excludes else []
    row["overrides"] = overrides.split(",") if overrides else []
    if ":" in bounds:
        lower, upper = bounds.split(":")
        if lower:
            row["minimum"] = json.loads(lower)
        if upper:
            row["maximum"] = json.loads(upper)
    elif bounds:
        row["choices"] = json.loads("[" + bounds + "]")


def describe(tool: str, name: str, row: dict[str, Any], observed: list[str]) -> None:
    row.update(package="IMOD", build="5.1.12", tool=tool, option=name, engine=tool)
    products, checks = PRODUCTS[tool]
    row["products"] = products.split(" / ")
    row["resources"] = ["CPU"]
    if tool == "alignframes":
        row["evidence"].extend(
            ["mrc/alignframes.cpp:53-104", "mrc/alignframes.cpp:145-235"]
        )
        if name in {"TestBinnings", "PairwiseFrames", "VaryFilter"}:
            row["evidence"].extend(["mrc/framealign.h:22-23", "mrc/alignframes.h:12"])
        if name == "MinForSplineSmoothing":
            row["evidence"].extend(
                ["mrc/alignframes.cpp:906-908", "mrc/alignframes.cpp:1507"]
            )
        if name == "FixedFrameDoses":
            row["evidence"].append("mrc/alignframes.cpp:3616-3625")
    if tool == "alignlog":
        row["evidence"].extend(["pysrc/alignlog:85-108", "pysrc/alignlog:153-262"])
    if tool == "beadtrack":
        row["evidence"].extend(
            [
                "flib/beadtrack/beadtrack.cpp:62-132",
                "flib/beadtrack/beadtrack.cpp:242-282",
                "flib/beadtrack/beadtrack.cpp:511-651",
            ]
        )
    if tool == "ctfplotter":
        row["evidence"].append("ctfplotter/main.cpp:131-188")
        if name == "PSResolution":
            row["evidence"].append("ctfplotter/myapp.h:47-48")
        if name == "AutoTruncateAndWeight":
            row["evidence"].append("IMOD/ctfplotter.adoc:488")
    if tool in ("alignframes", "mtffilter") and name in {
        "CriticalDoseFactors",
        "OptimalDoseScaling",
    }:
        row["evidence"].append("libcfshr/filtxcorr.c:378-395")
    if tool == "tilt":
        row["engine"] = "tilt (CPU) or tilt-gpu (CUDA)"
        row["resources"] += ["GPU only for the CUDA build with device proof"]
        row["evidence"].append("flib/tilt/tilt.cpp:3026-3115")
        if name == "COSINTERP":
            row["evidence"].extend(
                ["flib/tilt/tilt.cpp:4295-4300", "flib/tilt/tilt.cpp:4867-4870"]
            )
        if name in {"COSINTERP", "UseGPU", "ActionIfGPUFails"}:
            row["evidence"] += [
                "manpages/tilt.preman:18-27",
                "flib/tilt/tilt.cpp:3642-3681",
                "flib/tilt/tilt.cpp:5170-5178",
            ]
    if tool == "tiltalign":
        row["evidence"].append(
            "flib/tiltalign/tiltalign.cpp:1988-2018"
            if name.startswith(
                (
                    "Local",
                    "MinFids",
                    "MinSize",
                    "NumberOfLocal",
                    "TargetPatch",
                    "FixXYZ",
                    "OutputLocal",
                )
            )
            else "flib/tiltalign/tiltalign.cpp:325-392"
        )
        if (
            "Mapping" in name
            or "Grouping" in name
            or "NondefaultGroup" in name
            or name.endswith("Option")
        ):
            row["evidence"].extend(
                [
                    "IMOD/tiltalign.adoc:1151",
                    "flib/tiltalign/input_vars.cpp:104-657",
                    "flib/tiltalign/map_vars.cpp:350-383",
                ]
            )
    if tool == "tiltxcorr":
        row["evidence"].append("flib/model/tiltxcorr.f90:147-219")
        if name == "BinningToApply":
            row["evidence"].append("flib/model/tiltxcorr.f90:793-814")
        if name == "PixelSize":
            row["evidence"].extend(
                ["flib/model/tiltxcorr.f90:116-146", "flib/model/tiltxcorr.f90:663-692"]
            )
    if tool == "newstack" and name == "MemoryLimit":
        row["evidence"].append("manpages/newstack.preman:236-250")
    if tool in {"alignframes", "ctfphaseflip"}:
        row["resources"].append(
            "CPU build only here. CUDA requests require separate qualification"
        )
    if tool == "ctfplotter":
        row["resources"].append("Headless CPU build without Qt")
    if tool == "alignlog" and name == "StandardInput":
        row.update(
            coverage="excluded",
            limits="The shared PIP parser reads stdin but alignlog dispatches literal single-dash switches from argv. Use these before the positional log file",
        )
    row["evidence"].extend(observed)
    if row["coverage"] == "excluded":
        row["support"] = "Excluded. " + row["limits"]
        row["checks"] = (
            "Keep out of execution. Retain the historical spelling for discovery"
        )
    elif row["coverage"] in {"experimental", "undocumented"}:
        row["support"] = "Deferred. " + row["limits"]
        row["checks"] = "Preserve the diagnostic and refuse automatic use"
    else:
        row["evidence"].append("stage-6/6B/coverage.jsonl#" + tool + "." + name)
        row["support"] = (
            "Direct and typed native controls. Consult the per-option record for tested interactions. Only named job profiles publish results"
            if row["coverage"] == "common"
            else "Typed control and native parser delivery verified. A parsed setting need not affect this mode or produce a qualified result"
        )
        if tool == "tiltalign" and name in {
            "LocalTiltFixedView",
            "LocalTiltSecondFixedView",
            "LocalMagReferenceView",
        }:
            row["overrides"].append(
                "Fixing local XYZ clears nonzero local reference indices"
            )
        if tool == "ctfplotter" and name == "ScanDefocusRange":
            row["limits"] += (
                ". A scan can return success after changing the fit. Inspect the warning. The qualified scan uses TuneFittingAndSampling"
            )
        if tool == "mtffilter" and name in {
            "LowPassRadiusSigma",
            "HighPassSigma",
            "UnitsForFrequency",
            "FixedImageDose",
            "TypeOfDoseFile",
            "CriticalDoseFactors",
        }:
            row["limits"] += (
                ". A truncated response can leave X Nyquist unfiltered. The project profile refuses a radial table ending before 0.5 cycles per pixel"
            )
        if row["coverage"] == "common":
            row["checks"] = (
                "Compare native "
                + checks
                + ". Test interacting values, invalid boundaries and clean replay"
            )
        else:
            row["checks"] = (
                "Check typed CLI and configuration delivery to "
                + tool
                + ". Test interactions, bounds and replay in representative profiles"
            )
        if (tool, name) in READER_TYPES:
            row["support"] = (
                "Autodoc and application types differ. The typed renderer uses the native getter shape. Confirm file-dependent effects independently"
            )
        if tool == "tiltxcorr" and name == "PixelSize":
            row["support"] = (
                "Documented interface only. No matching application reader identified"
            )
            row["checks"] = (
                "Confirm whether the engine consumes the setting before using it to interpret spacing"
            )
        if tool == "ctfplotter" and name == "AutoTruncateAndWeight":
            row["support"] = (
                "Mode 3 deferred as experimental. Modes 0 and 1 have no execution qualification"
            )


def generate(imod: Path, source: Path) -> list[dict[str, Any]]:
    index = baseline()
    if (imod / "VERSION").read_text().strip() != "5.1.12":
        raise ValueError("Unexpected IMOD release")
    files = {f for ss in SOURCES.values() for f in ss} | EXTRA_SOURCES
    digest = hashlib.sha256()
    for file in sorted(files):
        digest.update((source / file).read_bytes())
    if (
        digest.hexdigest()
        != "65fe6857c289db1207aa24a252f40f9f8622380a9f7ec709590fe3b3300c631d"
    ):
        raise ValueError("Unexpected IMOD source revision")
    observations = controls(index)
    rows = []
    for tool in sorted(SOURCES):
        options = refs(tool, index, imod, source)
        specs = SPECS[tool].splitlines() + [
            "usage - switch Show native command help",
            ("*" if tool in {"tilt", "tiltalign"} else "")
            + "StandardInput - switch Read PIP option lines from standard input|Use the full spelling in scripts. Until EndInput or EOF. Explicit booleans may use 0 or 1. Later scalar entries replace prior values",
        ]
        for n in ("Parameter", "ParameterFile"):
            if n in options:
                specs.append(
                    f"{n} - file Read PIP settings from a file|Audit the effective values after expanding all entries"
                )
        for entry in filter(None, specs):
            name = entry.split()[0].lstrip("*~!?")
            rec = options.pop(name)
            annotation(entry, rec)
            describe(tool, name, rec, observations.pop((tool, name), []))
            rows.append(rec)
        if options:
            raise ValueError(f"Unannotated {tool} fields {options.keys()}")
    if observations:
        raise ValueError(f"Unreconciled executed controls {observations.keys()}")
    return sorted(rows, key=lambda r: (r["tool"], r["option"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imod", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    rows = generate(args.imod, args.source)
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    print(f"{len(rows)} options across {len(SOURCES)} IMOD tools")


if __name__ == "__main__":
    main()
