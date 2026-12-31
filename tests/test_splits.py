from sklearn.model_selection import GroupShuffleSplit

from src.data import load_wine_data, create_duplicate_groups


def test_group_split_no_leakage():
    df = load_wine_data()

    groups = create_duplicate_groups(df)

    X = df.drop(columns=["quality"])
    y = df["quality"]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])

    assert train_groups.isdisjoint(test_groups)


def test_split_reproducibility():
    df = load_wine_data()

    groups = create_duplicate_groups(df)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    X = df.drop(columns=["quality"])
    y = df["quality"]

    first = next(splitter.split(X, y, groups))
    second = next(splitter.split(X, y, groups))

    assert (first[0] == second[0]).all()
    assert (first[1] == second[1]).all()