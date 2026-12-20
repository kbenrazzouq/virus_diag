from pipeline.evaluator import Evaluator
from pipeline.predictor import ClinicalPredictor


class VirusDiagnosisSystem:
    """
    Produit final du pattern Builder.

    Objet complet et prêt à l'emploi : il regroupe le modèle entraîné,
    le scaler ajusté et le jeu de test. Il est construit uniquement par
    VirusModelBuilder et n'expose aucune logique de construction.
    """

    def __init__(self, model, scaler, X_test, y_test):
        self.model = model
        self.scaler = scaler
        self.X_test = X_test
        self.y_test = y_test
        self._predictor = ClinicalPredictor(model, scaler)

    def evaluate(self):
        """Évalue le modèle sur le jeu de test et retourne les métriques."""
        return Evaluator().evaluate(self.model, self.X_test, self.y_test)

    def diagnose(self, patient_data):
        """Retourne le diagnostic pour un patient (DataFrame d'une ligne)."""
        return self._predictor.diagnose(patient_data)

    def get_predictor(self):
        return self._predictor
