# Pet Adoption Speed Prediction

Predicting how fast a pet listed on PetFinder.my gets adopted (`AdoptionSpeed`, 5 classes: 0 = same day … 4 = not adopted within 100 days) from tabular data, description sentiment and photos.

Project for the Deep Learning course. Everything is in the notebook [`pet_adoption_speed.ipynb`](pet_adoption_speed.ipynb):

1. **Data and sampling**: a random subset of 2,500 labelled pets with their photos.
2. **Exploratory data analysis**: class imbalance, distributions, Welch's t-test (dogs vs. cats), one-way ANOVA (fee across classes), the effect of age on vaccination/sterilisation, description sentiment, correlations.
3. **Image analysis**: average photos of dogs and cats; photo sharpness (variance of the Laplacian) as an extra feature.
4. **Random Forest**: baseline, then a training set with extra examples of the rare class 0 and engineered features (age group, number of preventive treatments).
5. **MLP**: a fully connected network on the same features (PyTorch).
6. **CNN**: ResNet18 implemented from scratch and trained on photos only, with a split by pet so no pet appears in both sets.

## Results

All models are evaluated on the same test set (500 pets, stratified split).

| Model | Test accuracy |
|---|---|
| Random Forest + extra class-0 examples and engineered features | **0.396** |
| Random Forest (baseline) | 0.378 |
| MLP | 0.316 |
| CNN (ResNet18, photos only) | 0.280 |
| Majority class (baseline) | 0.290 |

Random Forest works best on this small tabular dataset. Photos alone carry little information about adoption speed; a pretrained CNN or combining photo and tabular features is the natural next step.

## Data

Download the [PetFinder.my Adoption Prediction](https://www.kaggle.com/c/petfinder-adoption-prediction/data) data from Kaggle and put it in `Data/`, so that it contains `train.csv`, `train_images/` and `train_sentiment/`. Then build the sentiment table:

```bash
python prepare_sentiment.py
```

The notebook creates the sampled subset in `MyData/` itself.

## Running

```bash
pip install -r requirements.txt
jupyter notebook pet_adoption_speed.ipynb
```

The CNN uses a GPU (CUDA or Apple MPS) when available; on Apple Silicon the whole notebook runs in about 4 minutes.
