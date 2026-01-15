# librerías
import numpy as np
import pandas as pd
import spacy
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import funciones as fn


class TextFeatureBuilder(BaseEstimator, TransformerMixin):
    """
    Transformer sklearn que:
    - Construye features desde texto (style, lexical, spacy, readability)
    - (Opcional) aplica PCA sobre embeddings vec_* aprendiendo SOLO en fit(train)
    - Permite seleccionar columnas finales + (opcionalmente) conservar pca_*
    """

    def __init__(
        self,
        columnas_seleccionadas=None,
        include_vector=False,
        pca_components=20,
        spacy_model="en_core_web_lg",
        batch_size=128,
        disable_spacy=None,   # ["ner"] para acelerar
        keep_vec_cols=False,  # si True: conserva vec_* además de pca_*
        random_state=123,
        return_df=False,
        use_f1=True,    # Funciones de estilo
        use_f2=True,    # Funciones lexicas
        use_f3=True,   # Funciones de spaCy y embeddings
        use_f4=True,   # Funciones de readability
        ):
        self.columnas_seleccionadas = columnas_seleccionadas
        self.include_vector = include_vector
        self.pca_components = pca_components
        self.spacy_model = spacy_model
        self.batch_size = batch_size
        self.disable_spacy = disable_spacy
        self.keep_vec_cols = keep_vec_cols
        self.random_state = random_state
        self.return_df = return_df
        self.use_f1 = use_f1
        self.use_f2 = use_f2
        self.use_f3 = use_f3
        self.use_f4 = use_f4


        self.scaler_ = None
        self.pca_ = None
        self.vec_cols_ = None
        self._nlp = None

    def _get_nlp(self):
        if self._nlp is None:
            if self.disable_spacy:
                self._nlp = spacy.load(self.spacy_model, disable=self.disable_spacy)
            else:
                self._nlp = spacy.load(self.spacy_model)
        return self._nlp

    def fit(self, X, y=None):
        X = pd.Series(X).fillna("")

        feats = self._build_features(X)

        if self.include_vector:
            self.vec_cols_ = [c for c in feats.columns if c.startswith("vec_")]
            if len(self.vec_cols_) == 0:
                raise ValueError("No se encontraron columnas vec_* para PCA. Revisa extract_spacy_features().")

            X_vec = feats[self.vec_cols_].to_numpy()
            X_vec = np.nan_to_num(X_vec, nan=0.0, posinf=0.0, neginf=0.0)

            self.scaler_ = StandardScaler().fit(X_vec)
            X_vec_scaled = self.scaler_.transform(X_vec)

            self.pca_ = PCA(
                n_components=self.pca_components,
                random_state=self.random_state
            ).fit(X_vec_scaled)

        return self

    def transform(self, X):
        X = pd.Series(X).fillna("")
        feats = self._build_features(X)

        # PCA sobre embeddings
        if self.include_vector:
            if self.vec_cols_ is None or self.scaler_ is None or self.pca_ is None:
                raise ValueError("TextFeatureBuilder: llama fit() antes de transform() cuando include_vector=True.")

            X_vec = feats[self.vec_cols_].to_numpy()
            X_vec = np.nan_to_num(X_vec, nan=0.0, posinf=0.0, neginf=0.0)

            X_vec_scaled = self.scaler_.transform(X_vec)
            X_pca = self.pca_.transform(X_vec_scaled)

            pca_cols = [f"pca_{i+1}" for i in range(X_pca.shape[1])]
            pca_df = pd.DataFrame(X_pca, columns=pca_cols, index=feats.index)

            if not self.keep_vec_cols:
                feats = feats.drop(columns=self.vec_cols_, errors="ignore")

            feats = pd.concat([feats, pca_df], axis=1)

        # Selección final: columnas seleccionadas + pca_*
        if self.columnas_seleccionadas is not None:
            keep = [c for c in self.columnas_seleccionadas if c in feats.columns]
            if self.include_vector:
                keep += [c for c in feats.columns if c.startswith("pca_")]
            feats = feats[keep]

        if self.return_df:
            return feats
        return feats.to_numpy()

    def _build_features(self, text_series):

        # style
        if self.use_f1:
            style_df = pd.json_normalize(text_series.apply(fn.extract_style_features))
            style_df.index = text_series.index
            style_df = style_df.fillna(0)
        else:
            style_df = pd.DataFrame(index=text_series.index)

        # readability
        if self.use_f4:
            readability_df = pd.json_normalize(text_series.apply(fn.readability_features))
            readability_df.index = text_series.index
            readability_df = readability_df.fillna(0)
        else:
            readability_df = pd.DataFrame(index=text_series.index)

        # lexical
        if self.use_f2:
            clean_texts = text_series.apply(fn.clean_text_basic)
            lexical_df = pd.json_normalize(clean_texts.apply(fn.extract_clean_lexical_features))
            lexical_df.index = text_series.index
            lexical_df = lexical_df.fillna(0)
        else:
            lexical_df = pd.DataFrame(index=text_series.index)

        # spacy
        if self.use_f3:
            nlp = self._get_nlp()
            spacy_feats = [
                fn.extract_spacy_features(doc, include_vector=self.include_vector)
                for doc in nlp.pipe(text_series.tolist(), batch_size=self.batch_size)
            ]
            spacy_df = pd.json_normalize(spacy_feats)
            spacy_df.index = text_series.index   # <<< CLAVE
            spacy_df = spacy_df.fillna(0)
        else:
            spacy_df = pd.DataFrame(index=text_series.index)

        combined = pd.concat([style_df, lexical_df, spacy_df, readability_df], axis=1)
        combined = combined.replace([np.inf, -np.inf], np.nan).fillna(0)
        return combined

