from sql_autoindex.model import IndexRecommendationModel


def test_model_training_and_prediction():
    model = IndexRecommendationModel()
    model.train_default()
    assert model.is_trained

    # Caso positivo: tabla grande (500k filas), alta cardinalidad (0.9), frecuencia alta, baja escritura
    good_candidate = [45000.0, 0.90, 1.0, 45.0, 500000.0, 14.0, 0.05]
    # Caso negativo: tabla pequena (200 filas), baja cardinalidad (0.005), alta escritura (0.85)
    bad_candidate = [250.0, 0.005, 0.0, 1.0, 200.0, 0.01, 0.85]

    probas = model.predict_proba([good_candidate, bad_candidate])
    assert probas[0] > 0.70
    assert probas[1] < 0.40
