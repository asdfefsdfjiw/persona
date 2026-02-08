import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

# Generate sample similarity matrix
np.random.seed(42)
n = 20
sample_matrix = np.random.rand(n, n)
sample_matrix = (sample_matrix + sample_matrix.T) / 2
np.fill_diagonal(sample_matrix, 1.0)

# Define all light colormap options
colormaps = []

# Option 1: Light Blues
blues_full = plt.cm.Blues(np.linspace(0, 0.85, 256))
cmap1 = LinearSegmentedColormap.from_list('light_blues', blues_full)
colormaps.append(('Light Blues (Default)', cmap1))

# Option 2: Warm Peach to Coral
cmap2 = sns.light_palette("#FF6B6B", as_cmap=True, reverse=False)
colormaps.append(('Peach to Coral', cmap2))

# Option 3: Mint Green
cmap3 = sns.light_palette("#20B2AA", as_cmap=True, reverse=False)
colormaps.append(('Mint Green', cmap3))

# Option 4: Lavender to Purple
cmap4 = sns.light_palette("#9370DB", as_cmap=True, reverse=False)
colormaps.append(('Lavender', cmap4))

# Option 5: Yellow-Orange-Red
cmap5 = sns.color_palette("YlOrRd", as_cmap=True)
colormaps.append(('Yellow-Orange-Red', cmap5))

# Option 6: Light Teal
teal_colors = plt.cm.GnBu(np.linspace(0, 0.8, 256))
cmap6 = LinearSegmentedColormap.from_list('light_teal', teal_colors)
colormaps.append(('Light Teal', cmap6))

# Option 7: Pink-Purple
cmap7 = sns.light_palette("#E91E63", as_cmap=True, reverse=False)
colormaps.append(('Pink-Purple', cmap7))

# Create preview figure
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.flatten()

for idx, (name, cmap) in enumerate(colormaps):
    ax = axes[idx]
    im = ax.imshow(sample_matrix, cmap=cmap, vmin=0, vmax=1, aspect='auto')
    ax.set_title(f'{idx+1}. {name}', fontsize=14, fontweight='bold', pad=10)
    ax.axis('off')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8)

# Remove the last empty subplot
axes[-1].remove()

plt.suptitle('Heatmap Colormap Preview - Choose Your Favorite!', 
             fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('colormap_preview.png', dpi=200, bbox_inches='tight')
plt.show()

print("\n" + "="*60)
print("Color Preview Generated!")
print("="*60)
print("\nAll colormaps avoid dark patches and look clean on paper.")
print("\nRecommendations:")
print("  • Option 1 (Light Blues): Professional, clean")
print("  • Option 2 (Peach-Coral): Warm, friendly")
print("  • Option 3 (Mint Green): Fresh, modern")
print("  • Option 5 (YlOrRd): Traditional, high contrast")
print("\nTo use a colormap, uncomment the corresponding line in")
print("plot_soft-token.py (lines 428-453)")
print("="*60 + "\n")
