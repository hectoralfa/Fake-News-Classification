# Detección de noticias falsas mediante rasgos lingüísticos y representaciones semánticas

Este repositorio contiene la implementación de un sistema de clasificación de noticias falsas basado en **procesamiento de lenguaje natural (NLP)**. El enfoque combina **rasgos lingüísticos explícitos** (morfosintácticos, estilísticos y de legibilidad) con **representaciones semánticas densas** (embeddings preentrenados de spaCy), evaluando su desempeño en distintos modelos de clasificación.

El objetivo principal es analizar cómo diferentes tipos de representaciones textuales influyen en la detección automática de desinformación.

---

## 📌 Objetivo del proyecto

Desarrollar y evaluar un pipeline de clasificación de noticias falsas que integre:

- Rasgos estilísticos y estructurales.
- Rasgos léxicos.
- Rasgos lingüísticos derivados de spaCy (POS, stopwords, tiempos verbales, etc.).
- Representaciones semánticas densas mediante embeddings preentrenados.
- Reducción de dimensionalidad mediante PCA (opcional).

---

## 🧠 Metodología

El proyecto sigue las siguientes etapas:

1. **Preprocesamiento del texto**  
   - Limpieza básica (URLs, menciones, hashtags).
   - Normalización.

2. **Extracción de características**  
   - Rasgos estilísticos (uso de mayúsculas, signos de puntuación, etc.).
   - Rasgos léxicos (riqueza léxica, longitud de palabras, etc.).
   - Rasgos lingüísticos (POS, proporción de stopwords, tiempos verbales).
   - Métricas de legibilidad (Flesch, SMOG, Gunning Fog).
   - Representaciones semánticas densas mediante embeddings de spaCy (`doc.vector`).

3. **Reducción de dimensionalidad (opcional)**  
   - Aplicación de PCA sobre los embeddings para reducir ruido y complejidad.

4. **Entrenamiento de modelos**  
   - Regresión logística (L1/Lasso).
   - Random Forest.
   - XGBoost.

5. **Evaluación**  
   - Accuracy
   - Precision
   - Recall (Sensibilidad)
   - F1-score
   - Especificidad
   - Matriz de confusión

---

## 📂 Estructura del repositorio

```text
├── scripts/
│   ├── funciones.py
│   ├── text_transformer.py
│   └── Detección_Noticias_Falsas.ipynb
├── data/
│   └── (descarga desde Kaggle)
├── README.md
```

📊 Resultados

Los modelos son evaluados bajo distintas configuraciones de representación textual. Se comparan combinaciones de:

Rasgos lingüísticos explícitos

Representaciones semánticas densas

PCA

Los resultados se resumen en términos de métricas estándar de clasificación binaria (Accuracy, Precision, Recall, F1-score), permitiendo analizar el impacto de cada tipo de representación.

(Aquí luego pondremos una tabla y una figura cuando quieras.)

📚 Paquetes utilizados

 - Python

 - spaCy

 - scikit-learn

 - XGBoost

 - pandas

 - numpy

 - textstat

✍️ Autor

Héctor Olivares
