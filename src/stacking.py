import numpy as np

from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold


class GroupedStackingClassifier(
    ClassifierMixin, BaseEstimator
):
    """
    Group-aware stacking classifier.

    Base models generate out-of-fold probabilities.
    A Logistic Regression meta-model combines them.
    """

    def __init__(
        self,
        estimators,
        n_splits=3,
        random_state=42,
        n_jobs=4
    ):
        self.estimators = estimators
        self.n_splits = n_splits
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _aligned_probabilities(self, model, X):
        """Align probabilities with global class labels."""

        probabilities = model.predict_proba(X)

        aligned = np.zeros(
            (len(X), len(self.classes_))
        )

        for column, label in enumerate(model.classes_):
            position = np.where(
                self.classes_ == label
            )[0]

            if len(position):
                aligned[:, position[0]] = probabilities[:, column]

        return aligned

    def fit(self, X, y, groups):
        X = np.asarray(X)
        y = np.asarray(y)
        groups = np.asarray(groups)

        self.classes_ = np.unique(y)

        cv = StratifiedGroupKFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state
        )

        meta_features = np.zeros(
            (
                len(X),
                len(self.estimators) * len(self.classes_)
            )
        )

        self.fitted_estimators_ = []

        for model_index, (name, estimator) in enumerate(
            self.estimators
        ):
            print(f"Training {name}...")

            start = model_index * len(self.classes_)
            end = start + len(self.classes_)

            for train_idx, valid_idx in cv.split(
                X, y, groups
            ):
                model = clone(estimator)

                model.fit(
                    X[train_idx],
                    y[train_idx]
                )

                meta_features[
                    valid_idx, start:end
                ] = self._aligned_probabilities(
                    model,
                    X[valid_idx]
                )

            # Fit final base model on all training data
            final_model = clone(estimator)
            final_model.fit(X, y)

            self.fitted_estimators_.append(
                (name, final_model)
            )

        self.meta_model_ = LogisticRegression(
            max_iter=2000
        )

        self.meta_model_.fit(
            meta_features,
            y
        )

        return self

    def predict_proba(self, X):
        X = np.asarray(X)

        meta_features = np.hstack([
            self._aligned_probabilities(model, X)
            for _, model in self.fitted_estimators_
        ])

        return self.meta_model_.predict_proba(
            meta_features
        )

    def predict(self, X):
        probabilities = self.predict_proba(X)

        return self.classes_[
            np.argmax(probabilities, axis=1)
        ]