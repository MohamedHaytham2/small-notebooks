# Three small notebooks

Three notebooks on the datasets that ship with scikit-learn, each one doing the boring parts properly: a fixed split, scaling inside the pipeline, a baseline before a model, and a number that is not chosen using the data it is reported on.

![Iris results](preview.png)

| Notebook | Question | Headline |
| --- | --- | --- |
| `iris.ipynb` | which of three classifiers is worth trusting on 150 flowers | k nearest neighbours wins cross-validation at 0.952, then loses the held-out half to logistic regression at 0.978 |
| `wine.ipynb` | how strongly to regularise | best `C` is 0.3 at 0.983 on cross-validation, and every value from 0.03 to 3 is within 0.008 of it |
| `diabetes.ipynb` | predict a progression score from ten measurements | mean absolute error 44.85 against a mean-prediction baseline of 62.98, and the error moves 4.2 across five splits |

## How to run them

```
pip install -r requirements.txt
jupyter notebook
```

Open any of the three. To run one from the command line and check it still works end to end:

```
jupyter nbconvert --to notebook --execute --inplace iris.ipynb
```

Every notebook is self-contained: the data comes from `sklearn.datasets`, so there is nothing to download and no path to fix.

## What each notebook shows

**iris.ipynb.** One stratified split, reused by every model. Scaling inside a pipeline so the scaler never sees the validation fold. Five-fold cross-validated accuracy on the training half, then a single look at the held-out half, a confusion matrix, and the misclassified flowers listed by their measurements. The point of the notebook is that the model that wins cross-validation is not the model that wins the test, which is what a 150-row dataset does.

**wine.ipynb.** A sweep of the regularisation strength `C` over six orders of magnitude, scored by the same folds each time, then one held-out check. It reports the flat region as well as the single best value, because on 178 samples the difference between neighbouring values is inside the noise.

**diabetes.ipynb.** A baseline first: predict the training mean and measure the error. Then ridge regression with an alpha sweep, a comparison against plain least squares, and the same model re-fitted on five different splits to show how much of the headline number is the split rather than the model.

## Results, as measured

Run on Python 3 with scikit-learn 1.7.2. The numbers below are the outputs stored in the notebooks.

**Iris**, 105 training rows and 45 held out, stratified, `random_state=7`:

| Model | 5-fold CV on train | Held-out accuracy | Errors of 45 |
| --- | --- | --- | --- |
| k nearest neighbours, k=5 | 0.9524 ± 0.0301 | 0.9333 | 3 |
| logistic regression | 0.9429 ± 0.0555 | 0.9778 | 1 |
| decision tree, depth 3 | 0.9429 ± 0.0555 | 0.9778 | 1 |

The confusion matrix for the cross-validation winner: setosa 15 of 15, versicolor 14 of 15, virginica 13 of 15.

**Wine**, 118 training rows and 60 held out, `random_state=11`:

| `C` | 0.001 | 0.01 | 0.03 | 0.3 | 3.0 | 100 |
| --- | --- | --- | --- | --- | --- | --- |
| CV accuracy | 0.644 | 0.966 | 0.975 | 0.983 | 0.983 | 0.966 |

Chosen `C` = 0.3, held-out accuracy 0.9833, one error in 60.

**Diabetes**, 353 training rows and 89 held out, `random_state=3`:

| Model | MAE | RMSE | R² |
| --- | --- | --- | --- |
| predict the training mean | 62.98 | 73.93 | 0 |
| ridge, alpha 0.01 | 44.85 | 56.22 | 0.416 |
| least squares | 44.85 | 56.22 | 0.416 |

Same model on five splits: MAE 46.17, 41.98, 45.21, 44.85, 42.78. Mean 44.2, spread 4.2.

## Limitations

- All three datasets are small, old and clean. Iris is 150 rows from one study, wine is 178 from one region, diabetes is 442 anonymised patients. None of them says anything about a new instrument, a new region or a new population.
- Accuracy is the right headline for iris and wine because the classes are balanced. On an imbalanced problem the same notebook would need precision, recall and a cost per error instead.
- There is no hyperparameter search beyond the single sweeps shown, and no nested cross-validation, so the reported cross-validated scores are slightly optimistic.
- The diabetes notebook's spread across splits (4.2 MAE) is larger than the difference between ridge and least squares (0.00), which is the honest reading: regularisation is not doing work at this size.
- Nothing here is a clinical, agricultural or chemical claim. These are teaching notebooks about method.

## If someone asks about them in an interview

**What are these?** Three short notebooks where the method matters more than the model: one fixed split, scaling where it belongs, a baseline, and a held-out number that was not used to choose anything.

**Which one would you point at?** The iris one, because it shows the thing people get wrong. k nearest neighbours wins the cross-validation and then loses the held-out half. If I had reported only the cross-validated score I would have shipped the weaker model and never known.

**What did you actually measure?** Everything in the tables above, from running the notebooks. The numbers in the README are copied out of the stored outputs, not typed by hand.

**Why no deep learning?** Because on 150 rows a neural network would fit the split, not the flowers. The interesting decision on a dataset this size is how you validate, not how big your model is.

**What is the weakest part?** The sweeps are single-level: one hyperparameter, one split, no nested cross-validation, so the cross-validated numbers are a little optimistic. On the diabetes set the honest headline is a range, not a number.

## Files

```
iris.ipynb        three classifiers, one split, confusion matrix, the errors listed
wine.ipynb        regularisation sweep and one held-out check
diabetes.ipynb    baseline, ridge sweep, spread across five splits
preview.png       the iris confusion matrix and the accuracy comparison
preview.py        builds preview.png from the numbers stored in iris.ipynb
requirements.txt  what to install to run the notebooks
```
