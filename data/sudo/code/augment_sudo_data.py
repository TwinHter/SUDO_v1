import pandas as pd

def augment_pairwise(df):
    df = df.copy()

    # =========================
    # 0. Build lookup table
    # =========================
    key_cols = ["profileName", "beerId_1", "beerId_2", "aspect"]

    # key -> label
    existing_map = {
        (row.profileName, row.beerId_1, row.beerId_2, row.aspect): row.label
        for row in df.itertuples()
    }

    # =========================
    # 1. Swap augmentation
    # =========================
    new_rows = []

    for row in df.itertuples():
        new_key = (row.profileName, row.beerId_2, row.beerId_1, row.aspect)

        new_label = {1: -1, -1: 1, 0: 0}[row.label]

        # check tồn tại
        if new_key not in existing_map:
            new_rows.append({
                "profileName": row.profileName,
                "beerId_1": row.beerId_2,
                "beerId_2": row.beerId_1,
                "aspect": row.aspect,
                "label": new_label,
                "review_1": row.review_2,
                "review_2": row.review_1
            })
            existing_map[new_key] = new_label  # cập nhật luôn

        else:
            # optional: check conflict
            if existing_map[new_key] != new_label:
                pass  # có thể log conflict ở đây

    # =========================
    # 2. Transitivity augmentation
    # =========================
    grouped = df[df["label"] != 0].groupby(["profileName", "aspect"])

    for (user, aspect), group in grouped:

        edges = []
        for row in group.itertuples():
            if row.label == 1:
                edges.append((row.beerId_1, row.beerId_2,
                              row.review_1, row.review_2))
            elif row.label == -1:
                edges.append((row.beerId_2, row.beerId_1,
                              row.review_2, row.review_1))

        for a1, b1, rev_a1, rev_b1 in edges:
            for a2, b2, rev_a2, rev_b2 in edges:
                if b1 == a2:
                    beer_a = a1
                    beer_c = b2

                    if beer_a == beer_c:
                        continue

                    new_key = (user, beer_a, beer_c, aspect)

                    # check tồn tại
                    if new_key not in existing_map:
                        new_rows.append({
                            "profileName": user,
                            "beerId_1": beer_a,
                            "beerId_2": beer_c,
                            "aspect": aspect,
                            "label": 1,
                            "review_1": rev_a1,
                            "review_2": rev_b2
                        })
                        existing_map[new_key] = 1

                    else:
                        # check conflict
                        if existing_map[new_key] != 1:
                            pass  # xử lý nếu muốn

    # =========================
    # 3. Combine
    # =========================
    df_new = pd.DataFrame(new_rows)
    df_aug = pd.concat([df, df_new], ignore_index=True)

    return df_aug

data = pd.read_csv(r"C:\work\Research_Same_User_Diff_Opinion\Data\After_process\train_main_data.csv")
augmented_data = augment_pairwise(data)
augmented_data.to_csv(r"C:\work\Research_Same_User_Diff_Opinion\Data\After_process\train_augmented_data.csv", index=False)