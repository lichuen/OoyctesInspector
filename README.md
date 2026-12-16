# OocyteLab — H&E Egg Auto-Segmentation & Morphometry

A local desktop & web application for auto-segmenting, staging, and measuring egg/oocyte sizes from H&E-stained histological slide photos using **Cellpose-SAM** (`cellpose>=4.0`, `cpsam_v2`) and a human-in-the-loop **Hybrid Random Forest + MobileNetV3-Small** nucleus classifier.

## Quick Start (Standalone Desktop `.exe` — No Browser Needed)

Double-click **`OocyteLab.lnk`** in the project root, or launch:

```powershell
.\dist\OocyteLab\OocyteLab.exe
```

To rebuild the `.exe` after any code edits:

```powershell
.\build_exe.ps1
```

## Browser Mode (Optional)

```powershell
.\start_app.ps1
```

Then open **http://127.0.0.1:8000** in your browser.

## Key Features
- **Filename Metadata Parser**: Automatically extracts Date, Location, Colony Code, Slide Code, and Egg Code (e.g., `230425WLT_LP48_01C_egg1.tif` → `2023-04-25`, `WLT`, `LP48`, `01C`, `egg1`).
- **Cellpose-SAM Auto-Segmentation**: Configurable resolution (`384 px` – `Full native`), CPU `float32` optimization, automatic CUDA GPU support, and background batch queue.
- **Human-in-the-Loop Hybrid ML Classifier**: Global 3-class Random Forest + pretrained `MobileNetV3-Small` classifier (`Nucleus`, `No-nuc`, `Non-egg`) that learns permanently from your annotations across all projects and highlights uncertain eggs for fast review.
- **Publication-Standard Feret GMD**: $\text{GMD} = \sqrt{D_{\max} \times D_{\perp}}$ strictly clipped inside each segmented mask, plus draggable red/yellow axis handles for fine-tuning on individual eggs.
- **Oogenesis Staging & Gametogenesis Assessment**: Per-egg Stage I–V + Atretic grading (keyboard shortcuts `1`–`5`, `A`, `Tab`), auto-computed stage distributions, and structured Oogenesis + Spermatogenesis (Stage I–IV) assessment notes.
- **3-Sheet Excel (`.xlsx`), CSV & Annotated Overlay PNG Exports**: Exports *Egg Measurements*, *Slide Summary*, and *Stage Breakdown* sheets per project.
