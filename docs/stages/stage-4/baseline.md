# Stage 4 baseline and operation ownership

Local qualification on Ubuntu 26.04.1 under WSL 2, December 23, 2026. The starting tree is 0cca33e (WedgeTomo 0.3.0). [Frozen checks](verification.md) distinguish execution from a validated scientific conversion. The full private inventory under evidence/stage-4/G0 includes binary and launcher hashes, shared libraries, source traces, driver and package records. No version string enables execution by itself.

| Operation | Implementation and boundary | G0 evidence |
|---|---|---|
| Frame correction | IMOD 5.1.12 alignframes on CPU, separate executable | Motion control on seven known shifts, 512², 4 Å/pixel, correlation >0.99999 with independent sum |
| Fiducial alignment | IMOD point2model and Tiltalign, then Newstack | P1 supplied tracks. No automatic picking |
| Patch alignment | IMOD Tiltxcorr, Xftoxg, Newstack, Imodchopconts, Model2point, Tiltalign, Xfproduct | 21-view staged chain emitted 21 transforms and registered 512² planes. Original 41-view TS_1 preparation absent |
| Weighted backprojection | IMOD Tilt CPU and a separate CUDA build with GPU errors fatal | COSINTERP 0 on both, 480 observed backprojection kernels, peak-relative discrepancy 0.000345, all 12 P1 landmarks exact. Default CPU interpolation differs |
| Movie alignment | WarpTools 2.0.0dev41 py311ha998128_0 fs_motion launches WarpWorker2 with libNativeAcceleration | 478 observed kernels including 198 ShiftGet calls. Seven-frame motion error ≤0.041 px per axis. Native mode 12 full export had 49× central intensity, halves 3× and 4×. Verify normalization independently in G5 |
| CTF | Warp fs_ctf, coupled fs_motion_and_ctf, and ts_ctf | Separate profiles. Require spectra and hand evidence for use |
| Alignment | Warp ts_aretomo3, ts_aretomo, ts_etomo_fiducials and ts_etomo_patches delegate to different external tools | No wrapper qualified. ts_import_alignments is an importer. Require reload and identity tests |
| Reconstruction | Warp ts_reconstruct through GPU worker | Require independent device and mapping checks before use |
| Alignment plus volume | [AreTomo3 2.2.2](https://github.com/czimaginginstitute/AreTomo3/releases/tag/v2.2.2), command 1, explicit global fit, full and genuine half stacks, mode 1, WBP | 21 rows in section order, no exclusions, 512 × 512 × 128 XYZ, 15,826 BackProj kernels. Measured axis 7.601° despite zero input axis. Coupled CTF estimation ran even with correction off. Neither the fit nor the CTF is scientifically qualified |
| Other AreTomo3 operations | Command 0 movie pipeline, command 2 restoration and TIFF loading | Unverified. The installed manual is 2.2.0. The source assessment in the development checkout at reverse_engineer/ARETOMO_ALIGNMENT.md covers another build. A libtiff symbol version warning persists. Keep TIFF and automatic reuse disabled |
| RELION 5.1.1 movies | relion_run_motioncorr --use_own uses CPU/OpenMP. --use_motioncor2 delegates to the separately installed MotionCor2 executable | No built-in CUDA motion method. [UCSF distribution](https://msg.ucsf.edu/software) requires a request. No registration or substitution of another producer |
| RELION CTF | relion_run_ctffind executes CTFFIND | No native GPU estimator here. No tested CTFFIND integration |
| RELION series alignment, optional CTF and WBP | relion_align_tiltseries calls IMOD or AreTomo2. The Python tilt-series entry uses other wrappers | GPU arguments choose an external producer. The AreTomo3 stack command cannot stand in for the AreTomo2 interface |
| RELION reconstruction | relion_tomo_reconstruct_tomogram and MPI variant share CPU code | Double CPU real-space reconstruction reproduced on P1. No native CUDA tomography route in this revision. Fourier and MPI paths inspected only |

## RELION source trace

The [pinned source](https://github.com/3dem/relion/tree/e7823d2650c1ee752f819f27ab173c1839a05b47) matches the input digest in the [build recipe](../../../scripts/build_ubuntu_cpu.sh). Paths below are relative to its src directory. The GPU-enabled relion_refine binary from a separate build exercises classification and is outside this decision.

* pipeline_jobs.cpp:1525–1527,1778–1780,6704–6706,6826–6828 identify the launched programs. apps/run_motioncorr.cpp calls MotioncorrRunner. motioncorr_runner.cpp:99–143 selects exactly one branch. Device enumeration at 228–235 is for the external program. Lines 527–530,552–644 forward the GPU argument. executeOwnMotionCorrection at 1107 onward uses host loops, FFTs and OpenMP, including movie loading and dose processing. renderEER.cpp is a host reader.
* apps/run_ctffind.cpp enters CtffindRunner. ctffind_runner.cpp:57,99–104,642,738 resolves a separate executable and writes command input. Including a CUDA utility header does not provide device estimation.
* apps/align_tiltseries.cpp and align_tiltseries_runner.cpp:43–61,241–248,371–455,463–587 select an external command. The GPU ID is part of the AreTomo command string. tomography_python_programs/align_tilt_series/aretomo/align_tilt_series.py:6,47–59 passes GPU IDs into lil_aretomo.
* jaz/tomography/apps/reconstruct_tomogram{,_mpi}.cpp both call TomoBackprojectProgram. MPI partitions tomograms by rank. jaz/tomography/programs/reconstruct_tomogram.cpp:238–267,394–605,646–812 selects Fourier inversion or real-space summation. The former calls BackProjector::reconstruct (backprojector.cpp:1382) with host data. The latter calls jaz/tomography/projection/real_backprojection.h:136–197, a CPU voxel loop, then optional host PSF correction. Source scans of jaz/tomography and jaz/image found no CUDA, cuFFT or GPU dispatch. Linking libraries for a different target cannot change that call path.

## Repeating the checks

Use [the CPU guide](../../ubuntu-cpu.md) and pinned sources. On this host the installation uses GCC 15, the IMOD initialization fix, and separate CUDA 12.9 and CPU prefixes. The [synthetic scene](../../../scripts/stage4/scene.py) needs only NumPy and mrcfile. Keep scratch output outside the checkout. Record the exact binary identity at each trial.

1. Install the baseline in a new environment with the tested constraints. For current verification use the [scoped portable and CPU checks](qualification.md#repeat-the-checks) and both modes of scripts/demo.py. The historical baseline predates this selection.
2. Generate the S4 scene with `python scripts/stage4/scene.py NEW_DIRECTORY`. Pass movies/frame.mrc to alignframes with alignment and sum binning 1, mode 2 and pixel size 0.4 nm. Use the same movie with Warp create_settings, exposure 0, bin 0 and fs_motion, grid 1x1x3 with both averages and halves. Run only on the pinned environment. Check XML, frame_motion.json and intensities.
3. Restrict CUDA visibility to one physical device. IMOD numbering starts at 1 for explicit GPU selection. Set UseGPU 1 and ActionIfGPUFails 2,2 on the private copy of the P1 Tilt input. For the matched control set COSINTERP 0 in both runs. Use CUDA activity records to check the backprojection.
4. For the separate AreTomo3 probe, stage scene.mrc, scene_ODD.mrc, scene_EVN.mrc and scene_TLT.txt together. Use the literal full input path including extension, fresh empty output, temporary and log directories, Cmd 1, Serial 0, Resume 0, Align 1, AtPatch 0 0, TiltAxis 0 −1, TiltCor 0 0, OutImod 1, DarkTol 0, AtBin 1, SplitSum 0, 4 Å/pixel, 300 kV, Cs 2.7, amplitude 0.07, zero phase, CorrCTF 0, AlignZ and VolZ 128, Wbp 1, FlipVol 1. Inspect native acquisition order separately from section order. This is an isolated readiness trial.

These results apply to the recorded inputs and launchers only. The public tree excludes research files, proprietary binaries and local paths. Keep G5 and G6 controls separate from this baseline.
