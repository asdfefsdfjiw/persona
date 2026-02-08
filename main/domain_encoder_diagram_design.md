# Domain Encoder Architecture Diagram - Design Specification

## Overall Layout
- Horizontal flow from left to right: Input → Encoding → Bank → Fusion → Output
- Clean, academic style with soft colors
- 5 main sections with clear visual separation

## Section 1: Multi-View Input Data (Left, ~15% width)

**Visual Elements:**
- Three stacked rounded rectangles representing different views:
  - **View 1 (Top, Blue tint)**: "Distributional Features" 
    - Small icon: histogram/bar chart
    - Label: h^(1)_i, r^(1)_i
  - **View 2 (Middle, Green tint)**: "Pragmatic Ratios"
    - Small icon: percentage/ratio symbol
    - Label: h^(2)_i, r^(2)_i
  - **View 3 (Bottom, Orange tint)**: "Semantic Signatures"
    - Small icon: text/keywords symbol
    - Label: h^(3)_i, r^(3)_i

- Each view box shows:
  - Feature vector (small matrix visualization)
  - Reliability score badge (circular, showing r^(v)_i)

## Section 2: Reliability-Calibrated Graph Encoding (Center-Left, ~25% width)

**Top Component: k-NN Neighborhood Construction**
- Small graph visualization showing:
  - Central query node (domain i) in dark blue
  - k=5 neighbor nodes in lighter blue arranged in circle
  - Dashed edges connecting them
  - Label: "N_k(i)"

**Middle Component: Reliability-Weighted Attention**
- Three parallel processing lanes (one per view):
  - Each lane shows:
    - Similarity computation: cos(h^(v)_i, h^(v)_j)
    - Reliability weighting: r^(v)_i × r^(v)_j
    - Temperature scaling: τ_i
    - Softmax normalization
  - Formula displayed: α^(v)_ij = exp(r^(v)_i r^(v)_j cos(...)/τ_i) / Σ

**Bottom Component: Multi-View Message Passing**
- Three message vectors m^(v)_i (color-coded by view)
- Aggregation arrows pointing to fusion node
- Formula: m^(v)_i = Σ α^(v)_ij W_v h^(v)_j

## Section 3: Reliability-Gated Fusion (Center, ~20% width)

**Top: Reliability Gate**
- Three reliability scores r^(v)_i feeding into softmax
- Gate weights visualization: g^(1)_i, g^(2)_i, g^(3)_i
- Formula: g^(v)_i = softmax_v(β · r^(v)_i)

**Middle: Weighted Message Fusion**
- Three colored message vectors being combined
- Multiplication symbols with gate weights
- Summation symbol

**Bottom: Wasserstein Barycenter Refinement**
- Small oval showing "W_ε barycenter"
- Smoothing effect visualization (before/after)
- Normalization step

**Output: Domain Embedding z_i**
- Single unified vector (gradient fill from all view colors)
- Stored in cloud/database icon labeled "Domain Bank {z_d}"

## Section 4: Domain Embedding Bank (Center-Right, ~15% width)

**Visual:**
- Cylindrical database or cloud storage icon
- Grid of small vector thumbnails representing {z_d}_{d∈D_S}
- Labels showing: z_1, z_2, ..., z_d, ..., z_|D_S|
- Dimensions annotation: ∈ R^{d_e}

## Section 5: DomainEncoder with LODO Attention (Right, ~25% width)

**Top: Query Domain (LODO setup)**
- Single domain z_d highlighted in red/orange
- Label: "Query domain d (held-out)"
- Arrow pointing down

**Middle: Attention Mechanism**
- Query/Key projection visualization:
  - W_q projection from z_d → query vector
  - W_k projections from all z_{d'≠d} → key vectors
- Attention score computation box:
  - Bilinear similarity: (W_q z_d)^T (W_k z_{d'})
  - Cosine anchor: + γ·cos(z_d, z_{d'})
  - Softmax: a(d'|d)
- Attention weights visualization (heatmap/bar chart)

**Bottom: Attended Fusion**
- Weighted combination visualization
- Formula: z̄_d = Σ_{d'≠d} a(d'|d) · z_{d'}
- Output vector in gradient purple

**Loss Visualization (Small inset box):**
- Reconstruction: ||z̄_d - z_d||²
- Topology preservation: Σ(cos(z̄_d,z_{d'}) - cos(z_d,z_{d'}))²

## Section 6: Output (Far Right, ~5% width)

**Final Fused Embedding**
- Large rounded rectangle with gradient fill
- Label: "Fused Domain Condition z̄_t"
- Arrow pointing right to "→ Soft-Token Projector"
- Checkmarks showing:
  ✓ Low variance
  ✓ Topology-preserved
  ✓ Ready for injection

## Color Scheme
- View 1 (Distributional): Light blue (#6BB6FF)
- View 2 (Pragmatic): Light green (#7FD87F)
- View 3 (Semantic): Light orange (#FFB366)
- Graph encoding: Navy blue (#2C5AA0)
- Reliability scores: Gold (#FFD700)
- Attention weights: Purple gradient (#9B59B6 → #E8DAEF)
- Final output: Deep purple (#6C3483)
- Background: Clean white (#FFFFFF)
- Grid/structure lines: Light gray (#E5E7E9)

## Typography
- Title/section headers: Bold, sans-serif, 14pt
- Equations: LaTeX-style math font, 11pt
- Labels: Regular sans-serif, 9pt
- Annotations: Italic, 8pt

## Connections & Flow
- Main flow: Thick arrows (3px) in dark gray
- Data flow: Solid arrows
- Attention flow: Gradient arrows
- Loss computation: Dashed lines
- View separation: Subtle vertical divider lines

## Mathematical Notation Display
- Key equations shown directly on diagram in boxes:
  - Reliability-weighted attention formula
  - Gate weight formula
  - Fusion formula
  - LODO attention formula
- Small equation boxes with light background (#F8F9F9)

## Layout Proportions
```
[Multi-View] → [Graph Encoding] → [Fusion] → [Bank] → [DomainEncoder] → [Output]
   15%             25%              20%        15%         25%            5%
```

## Additional Visual Elements
- Small icons for different components (graph, attention, database)
- Reliability badges as circular indicators with numerical values
- Dimension annotations in subscript
- Light shadows for depth
- Rounded corners throughout (radius: 8px)
- Subtle gradients within components
