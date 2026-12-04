# DAS-IRAS Architecture Diagrams

This document outlines the architecture of the **Digital Answer Script Integrity, Rechecking and Assurance System (DAS-IRAS)** project. It includes both the high-level system data flow (mapping the folder structure and script executions) and the conceptual release-gate architecture.

## 1. Project Folder Structure & Data Flow

This diagram illustrates how the different files and directories in the repository interact to generate the dataset, run the analysis, and compile the research paper.

```mermaid
flowchart TD
    %% Define styles
    classDef script fill:#f9f2f4,stroke:#c7254e,stroke-width:2px;
    classDef data fill:#d9edf7,stroke:#31708f,stroke-width:2px;
    classDef output fill:#dff0d8,stroke:#3c763d,stroke-width:2px;
    classDef paper fill:#fcf8e3,stroke:#8a6d3b,stroke-width:2px;
    classDef test fill:#f4f0ec,stroke:#555,stroke-width:2px;

    %% Data Inputs
    subgraph Data Input
        RawCSV["datasets/osm_synthetic_dataset.csv<br>(Seed Dataset)"]:::data
    end

    %% Scripts and Modules
    subgraph Core Scripts
        GenDataset["generate_cbse_dataset.py<br>(Main Generator)"]:::script
        DasIrasLib["outputs_das_iras/scripts/das_iras_dataset.py<br>(Baseline Outcome Logic)"]:::script
        ModelPipeline["model_pipeline.py<br>(ML / Anomaly Detection Pipeline)"]:::script
    end

    %% Intermediate Data
    subgraph Processed Data
        GeneratedCSV["datasets/cbse_2026_osm_dataset.csv<br>(Simulated 5000 Scripts)"]:::data
    end

    %% Testing
    subgraph Testing
        TestPipeline["test_pipeline.py<br>(Gate Logic Pytest Suite)"]:::test
    end

    %% Analysis and Visuals
    subgraph Analysis & Visualization
        AnalysisScript["outputs_das_iras/scripts/das_iras_analysis.py<br>(Analysis Engine)"]:::script
        FiguresFolder["research paper/figures/<br>(32 Visualizations)"]:::output
    end

    %% Publication
    subgraph Publication
        LatexDoc["research paper/final papers/sn-article.tex<br>(Research Paper LaTeX)"]:::paper
        FinalPDF["DAS-IRAS Paper PDF"]:::output
    end

    %% Connections
    RawCSV --> GenDataset
    DasIrasLib -. "imported by" .-> GenDataset
    GenDataset --> GeneratedCSV
    
    GeneratedCSV --> ModelPipeline
    GeneratedCSV --> TestPipeline
    GeneratedCSV --> AnalysisScript
    
    AnalysisScript --> FiguresFolder
    FiguresFolder --> LatexDoc
    LatexDoc --> FinalPDF
```

## 2. DAS-IRAS Release Gate Architecture (Pre-Release Control Loop)

This flowchart represents the internal logic of the DAS-IRAS system as described in the paper. It illustrates the 9 mandatory quality gates a script must pass to be released.

```mermaid
flowchart TD
    classDef pass fill:#dff0d8,stroke:#3c763d;
    classDef fail fill:#f2dede,stroke:#a94442;
    classDef process fill:#f9f2f4,stroke:#c7254e;
    classDef gate fill:#d9edf7,stroke:#31708f,shape:rhombus;

    Start([Start: On-Screen Marking Script]) --> G1{1. Barcode Gate}
    
    G1 -- Valid --> G2{2. Pages Gate}
    G1 -- Invalid --> Quarantine[Quarantine / Human Review]:::fail
    
    G2 -- Complete --> G3{3. Scan Gate}
    G2 -- Missing/Cropped --> Quarantine
    
    G3 -- Legible --> G4{4. Identity Gate}
    G3 -- Blurred --> Quarantine
    
    G4 -- Matched --> G5{5. Eval Gate}
    G4 -- Mismatch --> Quarantine
    
    G5 -- Fully Marked --> G6{6. Totalling Gate}
    G5 -- Unchecked/Missed --> Quarantine
    
    G6 -- Accurate --> G7{7. QA Gate}
    G6 -- Arithmetic Error --> Quarantine
    
    G7 -- Pass --> G8{8. AI Gate}
    G7 -- Fail --> Quarantine
    
    G8 -- Clear --> G9{9. Recheck Gate}
    G8 -- Anomaly/Critical --> Quarantine
    
    G9 -- Complete --> Release([Result Release Eligible]):::pass
    G9 -- Pending --> Quarantine

    Quarantine --> HumanAudit[Human Auditor / Re-evaluation]:::process
    HumanAudit --> |Resolved| Release
```
