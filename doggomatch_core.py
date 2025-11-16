import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def recommend_breeds(user_prefs, data, top_n=3):
    trait_columns = [
        'Energy Level', 'Good With Young Children', 'Good With Other Dogs',
        'Adaptability Level', 'Shedding Level', 'Trainability Level'
    ]
    breed_traits = data[trait_columns].astype(float).to_numpy()
    user_vector = np.array([user_prefs[trait] for trait in trait_columns]).reshape(1, -1)
    similarities = cosine_similarity(user_vector, breed_traits)[0]

    data = data.copy()
    data['Similarity'] = similarities
    top_matches = data.sort_values(by='Similarity', ascending=False).head(top_n)
    return top_matches[['Breed', 'Similarity'] + trait_columns]


def explain_traits(breed_row, trait_info):
    explanations = []
    for trait in [
        'Energy Level', 'Good With Young Children', 'Good With Other Dogs',
        'Adaptability Level', 'Shedding Level', 'Trainability Level'
    ]:
        if trait in trait_info['Trait'].values:
            trait_val = int(breed_row[trait])
            col_name = f'Trait_{trait_val}'
            desc = trait_info.loc[trait_info['Trait'] == trait, col_name].values[0]
            explanations.append(f"- {trait}: {desc}")
    return "\n".join(explanations)
