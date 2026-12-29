# Decision Tree Fruit Classifier

![Learning guide showing the complete Excel dataset, seven fruit illustrations, the Apple prediction, all branches of the learned Decision Tree, and the libraries used.](assets/learning_guide.png)

**Study material for predictive Machine Learning models.** This small supervised classification example uses a **Decision Tree classifier** to identify a fruit from five binary features. The code stays in one short Python file, organized into `# %%` cells so each step can be studied in VS Code.

The default example predicts **Apple**. Changing only `Has_pit` from `0` to `1` changes that example to **Cherry**. The complete tree, rather than a truncated view, is generated at the end of the script.

## What this project teaches

- Reading an Excel dataset with pandas.
- Separating input features (`x`) from the target label (`y`).
- Fitting `sklearn.tree.DecisionTreeClassifier`.
- Predicting a class and interpreting the training distribution in its leaf.
- Reading and plotting a complete Decision Tree with matplotlib.

## Libraries

| Library | Role |
|---|---|
| **pandas** | Read the Excel table and organize the features. |
| **scikit-learn** | Train, inspect, and visualize the Decision Tree classifier. |
| **matplotlib** | Display and save the tree and the illustrated learning guide. |
| **openpyxl** | Excel file engine used by pandas for `.xlsx` files. |

## Run the example

Use Python 3.11 or newer. From the repository folder:

```bash
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Then install the requirements and run the script:

```bash
python -m pip install -r requirements.txt
python fruit_classifier.py
```

On Windows, activation is optional: use `.\.venv\Scripts\python.exe` instead of `python` in those last two commands.

In VS Code, select the `.venv` interpreter and choose **Run Python File in Terminal** to run all cells in order. The result appears in the terminal and the chart title. The complete tree opens in a matplotlib window and is saved to [`assets/decision_tree.png`](assets/decision_tree.png). In a headless environment, the image is still saved.

Expected output for the default input:

```text
PREDICTED FRUIT: Apple

Training examples in the selected leaf:
Apple    100%
```

**This 100% means one of one training records in that leaf is Apple. It is not a claim of 100% accuracy on real fruit.**

## The entire study dataset

The only dataset used by the script is [`data/fruits.xlsx`](data/fruits.xlsx). Each row is one illustrative classroom profile. `0 = no` and `1 = yes`.

| Fruit | Round | Juicy | Red | Sweet | Has_pit |
|---|---:|---:|---:|---:|---:|
| Banana | 0 | 0 | 0 | 1 | 0 |
| Cherry | 1 | 1 | 1 | 1 | 1 |
| Lemon | 1 | 0 | 0 | 0 | 0 |
| Apple | 1 | 1 | 1 | 1 | 0 |
| Strawberry | 0 | 1 | 1 | 1 | 0 |
| Pear | 1 | 1 | 0 | 1 | 0 |
| Tomato | 1 | 1 | 1 | 0 | 0 |

`Has_pit` refers to a hard central stone, such as a cherry pit. Small apple seeds do not count as a pit. These simplified profiles are not botanical definitions, sensory measurements, or a representative sample of varieties and ripeness stages. The tomato profile follows the classroom example and is not a general statement about tomato sweetness. The dataset is illustrative, not experimentally collected.

## Try another prediction

Edit the values in `new_fruit`, keeping the order of `features`:

```python
features = ['Round', 'Juicy', 'Red', 'Sweet', 'Has_pit']

# Round, juicy, red, sweet, no pit -> Apple
new_fruit = pd.DataFrame([[1, 1, 1, 1, 0]], columns=features)

# Round, juicy, red, sweet, with a pit -> Cherry
new_fruit = pd.DataFrame([[1, 1, 1, 1, 1]], columns=features)
```

Use one of these assignments at a time and rerun the file. The fruit name is never supplied to the model as an input feature.

## How to read the complete tree

![Complete learned Decision Tree, including all seven fruit leaves, with Apple as the default prediction.](assets/decision_tree.png)

Start at the top. For a condition such as `Sweet <= 0.5`, follow the **left branch for 0 (no)** and the **right branch for 1 (yes)**. Repeat until you reach a leaf.

- `samples` is the number of training rows that reached a node.
- `value` contains the training counts for the classes, ordered by `model.classes_`.
- `class` is the most frequent class at that node. An intermediate node label is not the final prediction; follow the branches to the leaf. Ties at intermediate nodes can display an arbitrary tied class.

The opening learning guide redraws this same fitted tree with simpler question labels and fruit illustrations. The green route shows the decisions used for the default Apple input. It does not prune branches or change the model.

## Scope and limitations

There is only **one record per fruit**. The demonstration input repeats a profile present in training, so its pure leaf is expected. There is no held-out evaluation, cross-validation, or measured generalization score in this project. Increasing the apparent certainty of a leaf would not establish real-world reliability.

An unseen or inconsistent combination can still receive a confident-looking result. This project demonstrates the predictive classification workflow and tree interpretation; it is not a production fruit recognition system.

A more rigorous next step would collect multiple observations per fruit, define measurement protocols, and evaluate on independent samples. That is intentionally outside the scope of this small learning example.

## Project files

```text
fruit_classifier.py           Simple, cell-based learning script
requirements.txt              Library requirements
README.md                     Learning guide and instructions
data/fruits.xlsx              The only study dataset
assets/learning_guide.png     Illustrated dataset and prediction overview
assets/decision_tree.png      Complete tree generated by the script
assets/fruit_illustrations.png Static fruit illustration asset
tools/build_readme_image.py   Rebuild the overview from the current data and model
tests/test_classifier.py     Checks for the learning example
.github/workflows/tests.yml  Automated checks on GitHub
```

## Checks and documentation artwork

```bash
python -m unittest discover -s tests -v
```

The checks verify that the binary profiles are distinct, that the pit feature separates Apple and Cherry, and that every node of the learned tree is drawn. They check the teaching example, not real-world prediction accuracy.

The fruit artwork is an AI-generated static illustration asset. The dataset table, results, highlighted route, and tree structure in the overview are generated programmatically from the actual Excel file and model. To rebuild that overview from the repository root:

```bash
python tools/build_readme_image.py
```
