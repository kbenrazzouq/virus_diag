from pipeline.virus_model_builder import VirusModelBuilder


class Trainer:
    """
    Orchestre la construction du pipeline via VirusModelBuilder.

    Toute la logique de construction (chargement, découpage, normalisation,
    dataset, entraînement) est déléguée au Builder.
    """

    def __init__(self, model, data_path):
        self.model = model
        self.data_path = data_path
        self.scaler = None
        self.system = None

    def train(self):
        system = (
            VirusModelBuilder(self.model, self.data_path)
            .load_data()
            .split_data()
            .scale_features()
            .build_dataset()
            .train_model()
            .build()
        )

        self.system = system
        self.scaler = system.scaler

        # Même contrat de retour qu'avant : main.py et api.py restent valides
        return system.model, system.X_test, system.y_test
