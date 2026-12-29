"""Build the README learning guide from the actual dataset and trained tree.

The fruit illustration strip is a static, AI-generated documentation asset.
All table values, branches, highlighted decisions and results come from the code.
Run from the repository root: python tools/build_readme_image.py
"""
import contextlib
import io
import runpy
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
with contextlib.redirect_stdout(io.StringIO()), patch('matplotlib.pyplot.show'):
    project = runpy.run_path(str(ROOT / 'fruit_classifier.py'))
plt.close('all')

data = project['df']
model = project['model']
features = project['features']
prediction = project['prediction']
new_fruit = project['new_fruit']
path = set(model.decision_path(new_fruit).indices)
fruit_order = ['Banana', 'Cherry', 'Lemon', 'Apple', 'Strawberry', 'Pear', 'Tomato']
illustrations = plt.imread(ROOT / 'assets' / 'fruit_illustrations.png')

# Export only pixel data to keep documentation assets free of source metadata.
plt.imsave(ROOT / 'assets' / 'fruit_illustrations.png', illustrations)
icons = {}
occupied = (illustrations[:, :, 3] > 0.3).sum(axis=0) > 3
boundaries = []
start = None
for index, present in enumerate(occupied):
    if present and start is None:
        start = index
    if start is not None and (not present or index == len(occupied) - 1):
        end = index if not present else index + 1
        if end - start > 20:
            boundaries.append((start, end))
        start = None
if len(boundaries) != len(fruit_order):
    raise ValueError('Expected seven separate fruit silhouettes in the illustration strip.')
for name, (left, right) in zip(fruit_order, boundaries):
    icon = illustrations[:, left:right]
    rows, columns = (icon[:, :, 3] > 0.1).nonzero()
    icons[name] = icon[max(0, rows.min() - 4):rows.max() + 5,
                       max(0, columns.min() - 4):columns.max() + 5]

INK, GREEN, MUTED = '#193c33', '#177358', '#576b65'
fig = plt.figure(figsize=(16, 16), dpi=140, facecolor='#f8faf7')
fig.text(0.06, 0.968, 'Decision Tree Fruit Classifier', fontsize=32,
         weight='bold', color=INK)
fig.text(0.06, 0.937, 'Study material for predictive Machine Learning models', fontsize=15, color=MUTED)
fig.text(0.06, 0.908, 'BUILT WITH   pandas  /  scikit-learn  /  matplotlib  /  openpyxl',
         fontsize=12, color=GREEN, weight='bold')

for index, fruit in enumerate(fruit_order):
    center = 0.06 + 0.88 * (index + 0.5) / 7
    icon_ax = fig.add_axes([center - 0.048, 0.775, 0.096, 0.108])
    icon_ax.imshow(icons[fruit])
    icon_ax.axis('off')
    fig.text(center, 0.758, fruit, ha='center', fontsize=12, color=INK)

fig.text(0.06, 0.719, '01  THE ENTIRE TRAINING DATASET', fontsize=13, weight='bold', color=INK)
fig.text(0.94, 0.719, '7 profiles   /   5 features   /   0 = no, 1 = yes',
         ha='right', fontsize=12, color=MUTED)
table_ax = fig.add_axes([0.06, 0.529, 0.88, 0.171])
table_ax.axis('off')
table_data = data.set_index('Fruit').loc[fruit_order].reset_index()
table = table_ax.table(cellText=table_data.values,
    colLabels=['Fruit', 'Round', 'Juicy', 'Red', 'Sweet', 'Has a pit'],
    colWidths=[0.26, 0.148, 0.148, 0.148, 0.148, 0.148],
    cellLoc='center', bbox=[0, 0, 1, 1])
table.auto_set_font_size(False)
table.set_fontsize(14)
for (row, column), cell in table.get_celld().items():
    cell.set_edgecolor('#e0e8e1')
    cell.set_linewidth(0.7)
    if row == 0:
        cell.set_facecolor(INK)
        cell.get_text().set_color('white')
        cell.get_text().set_weight('bold')
    else:
        highlighted = table_data.iloc[row - 1]['Fruit'] == prediction
        cell.set_facecolor('#dceee3' if highlighted else ('white' if row % 2 else '#f0f4ef'))
        cell.get_text().set_color(INK)
        if highlighted:
            cell.get_text().set_weight('bold')
fig.text(0.06, 0.511, 'Illustrative classroom profiles, not botanical definitions or field measurements.',
         fontsize=11, color=MUTED)

result_box = FancyBboxPatch((0.06, 0.419), 0.88, 0.073,
    boxstyle='round,pad=0.008', transform=fig.transFigure,
    facecolor='#e6f1e9', edgecolor='#c8dfcf', linewidth=1)
fig.add_artist(result_box)
fig.text(0.08, 0.473, '02  PREDICTED FRUIT', fontsize=11, weight='bold', color=GREEN)
fig.text(0.08, 0.438, prediction, fontsize=29, weight='bold', color=INK)
input_summary = '   '.join(f"{name.replace('Has_pit', 'Has a pit')} = {int(new_fruit.iloc[0][name])}"
                           for name in features)
fig.text(0.36, 0.469, input_summary,
         fontsize=13, weight='bold', color=INK)
leaf = model.apply(new_fruit)[0]
leaf_size = int(model.tree_.n_node_samples[leaf])
proportion = float(project['leaf_distribution'][prediction])
leaf_count = round(proportion * leaf_size)
fig.text(0.36, 0.442,
         f'{proportion:.0%} in this leaf = {leaf_count} of {leaf_size} training profiles. Not real-world accuracy.',
         fontsize=11.5, color=MUTED)

fig.text(0.06, 0.389, '03  THE COMPLETE LEARNED DECISION TREE', fontsize=13, weight='bold', color=INK)
fig.text(0.06, 0.367, 'Read top to bottom. Each question splits into No (0) on the left and Yes (1) on the right.',
         fontsize=11.5, color=MUTED)
fig.text(0.94, 0.346, f'Green route = {prediction} prediction', fontsize=11, ha='right', color=GREEN, weight='bold')
ax = fig.add_axes([0.035, 0.065, 0.93, 0.28])
ax.set_xlim(0, 1)
ax.set_ylim(-0.055, 1.055)
ax.axis('off')
structure = model.tree_
positions = {}
leaves = [node for node in range(structure.node_count) if structure.children_left[node] == -1]


def layout(node=0, depth=0):
    """Space the actual leaves evenly; place each parent above its children."""
    if structure.children_left[node] == -1:
        x_pos = (leaves.index(node) + 0.5) / len(leaves)
    else:
        x_pos = (layout(structure.children_left[node], depth + 1)
                 + layout(structure.children_right[node], depth + 1)) / 2
    positions[node] = (x_pos, 1 - depth / (model.get_depth() + 0.5))
    return x_pos


layout()
questions = {'Round': 'Round?', 'Juicy': 'Juicy?', 'Red': 'Red?',
             'Sweet': 'Sweet?', 'Has_pit': 'Has a pit?'}
for node, (x_pos, y_pos) in positions.items():
    for child in [structure.children_left[node], structure.children_right[node]]:
        if child >= 0:
            cx, cy = positions[child]
            highlighted = node in path and child in path
            ax.annotate('', xy=(cx, cy + 0.055), xytext=(x_pos, y_pos - 0.055),
                arrowprops=dict(arrowstyle='->', lw=2.5 if highlighted else 1.2,
                                color=GREEN if highlighted else '#9aaca4'))
            branch = 'No (0)' if child == structure.children_left[node] else 'Yes (1)'
            ax.text(x_pos * 0.38 + cx * 0.62, y_pos * 0.48 + cy * 0.52, branch,
                    ha='center', fontsize=10.5, color=GREEN if highlighted else MUTED,
                    bbox=dict(facecolor='#f8faf7', edgecolor='none', pad=1.5))

for node, (x_pos, y_pos) in positions.items():
    if structure.children_left[node] == -1:
        fruit = model.classes_[structure.value[node][0].argmax()]
        image = OffsetImage(icons[fruit], zoom=0.13)
        ax.add_artist(AnnotationBbox(image, (x_pos, y_pos + 0.015), frameon=False))
        ax.text(x_pos, y_pos - 0.09, fruit, ha='center', va='center', fontsize=12,
                weight='bold', color=GREEN if node in path else INK)
    else:
        question = questions[features[structure.feature[node]]]
        ax.text(x_pos, y_pos, question, ha='center', va='center', fontsize=13,
                weight='bold', color=INK,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='#dceee3' if node in path else 'white',
                          edgecolor=GREEN if node in path else '#b9c9bf'))

fig.text(0.06, 0.022, 'A learning demonstration: one record per fruit, no held-out test set, and no claim of generalization.',
         fontsize=11.5, color=MUTED)
fig.savefig(ROOT / 'assets' / 'learning_guide.png', dpi=160, facecolor=fig.get_facecolor())
plt.close(fig)
print('Saved assets/learning_guide.png from the current Excel data and trained model.')
