# %% Load the Excel dataset

import pandas as pd

df = pd.read_excel('data/fruits.xlsx')
print(df)

# %% Create a Decision Tree classifier

from sklearn import tree

model = tree.DecisionTreeClassifier(random_state=42)

# %% Select the target and features

y = df['Fruit']
features = ['Round', 'Juicy', 'Red', 'Sweet', 'Has_pit']
x = df[features]

# %% Train the model on the seven illustrative profiles

model.fit(x, y)

# %% Predict one fruit: 1 = yes, 0 = no

# This fruit is round, juicy, red, sweet, and has no hard central pit.
# Small seeds, such as apple seeds, do not count as a pit.
new_fruit = pd.DataFrame([[1, 1, 1, 1, 0]], columns=features)
prediction = model.predict(new_fruit)[0]
print(f'\nPREDICTED FRUIT: {prediction}')

# %% Inspect the class proportions in the final leaf

probabilities = model.predict_proba(new_fruit)[0]
leaf_distribution = pd.Series(probabilities, index=model.classes_)
print('\nTraining examples in the selected leaf:')
print(leaf_distribution[leaf_distribution > 0].map(lambda value: f'{value:.0%}').to_string())
print('100% in a leaf is not 100% real-world accuracy. This is a study dataset.')

# %% Plot and save the complete tree

import matplotlib.pyplot as plt

plt.figure(figsize=(13, 6.5), dpi=100)
tree.plot_tree(
    model,
    feature_names=features,
    class_names=model.classes_,
    filled=True,
    rounded=True,
    impurity=False,
    fontsize=9
)
plt.suptitle(f'PREDICTED FRUIT: {prediction}', fontsize=19, fontweight='bold')
plt.title('Complete Decision Tree | Each binary rule: left = no (0), right = yes (1)', fontsize=10)
plt.tight_layout()
plt.savefig('assets/decision_tree.png', dpi=180, bbox_inches='tight')
plt.show()
