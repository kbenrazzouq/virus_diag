from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from core.dataset import Dataset
from pipeline.virus_diagnosis_system import VirusDiagnosisSystem
from utils.preprocessing import Preprocessing


class VirusModelBuilder:
    """
    Builder : construit pas à pas un VirusDiagnosisSystem complet.

    Ordre des étapes (imposé, une erreur claire est levée sinon) :
        load_data -> split_data -> scale_features -> build_dataset
        -> train_model -> build

    Chaque étape retourne `self` (interface fluide) et peut être testée
    individuellement.
    """

    def __init__(self, model, data_path, test_size=0.25, random_state=42):
        self._model = model
        self._data_path = data_path
        self._test_size = test_size
        self._random_state = random_state
        self._scaler = StandardScaler()

        self._X = self._y = None
        self._X_train = self._X_test = None
        self._y_train = self._y_test = None
        self._train_dataset = None
        self._trained = False

    # ---------- étapes de construction ----------

    def load_data(self):
        self._X, self._y = Preprocessing(self._data_path).load_data()
        return self

    def split_data(self):
        self._require(self._X is not None, "load_data()")
        (self._X_train, self._X_test,
         self._y_train, self._y_test) = train_test_split(
            self._X,
            self._y,
            test_size=self._test_size,
            random_state=self._random_state,
            stratify=self._y,
        )
        return self

    def scale_features(self):
        self._require(self._X_train is not None, "split_data()")
        self._X_train = self._scaler.fit_transform(self._X_train)
        self._X_test = self._scaler.transform(self._X_test)
        return self

    def build_dataset(self):
        self._require(self._X_train is not None, "split_data()")
        self._train_dataset = Dataset(self._X_train, self._y_train)
        return self

    def train_model(self):
        self._require(self._train_dataset is not None, "build_dataset()")
        X_train, y_train = self._train_dataset.get_data()
        self._model.fit(X_train, y_train)
        self._trained = True
        return self

    # ---------- produit final ----------

    def build(self):
        self._require(self._trained, "train_model()")
        return VirusDiagnosisSystem(
            model=self._model,
            scaler=self._scaler,
            X_test=self._X_test,
            y_test=self._y_test,
        )

    @staticmethod
    def _require(condition, step):
        if not condition:
            raise RuntimeError(f"Étape manquante : appelez d'abord {step}.")
