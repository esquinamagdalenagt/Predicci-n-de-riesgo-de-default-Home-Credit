# Predicción de riesgo de default: Home Credit

## Resumen
Modelo de clasificación para predecir si un cliente tendrá dificultades de pago,
usando la tabla principal de la competencia Home Credit Default Risk (Kaggle).
**AUC en validación: 0.7710 | Score en Kaggle (envío tardío): 0.76202 (private)**

## Datos
- Fuente: Kaggle, Home Credit Default Risk (`application_train.csv`)
- ~307,000 clientes, ~8% con default (clases desbalanceadas)
- Los datos no están en el repositorio; descárgalos de Kaggle y colócalos en `data/`

## Metodología
1. **EDA** y detección de problemas: valor centinela en `DAYS_EMPLOYED`, ingreso
   absurdo (117M) con perfil incoherente, `CNT_CHILDREN = 19`, categorías raras.
2. **Limpieza sin leakage:** split antes de imputar, escalar o codificar; todo el
   preprocesamiento dentro de un `Pipeline` de scikit-learn.
3. **Feature engineering:** ratios financieros (plazo del crédito, crédito/precio del bien...).
4. **Modelos:** regresión logística, Random Forest y LightGBM.
5. **Tuning** de LightGBM con validación cruzada estratificada sobre train.

## Resultados

| Experimento | AUC val LightGBM | Decisión |
|---|---:|---|
| Baseline | 0.7595 | Punto de partida |
| +5 ratios financieros | 0.7678 | Conservar |
| +employed/age, credit/employment, annual payment/goods price | 0.7680 | Descartar (diferencia de 0.0002, dentro del ruido; se elige el modelo más simple) |
| +employed/age, credit/employment | 0.7676 | Descartar |
| +min/max/std de EXT_SOURCE | 0.7676 | Descartar |
| +interacciones de EXT_SOURCE | 0.7680 | Descartar (diferencia de 0.0002; se elige el modelo más simple) |
| +5 ratios financieros y validación cruzada | 0.7710 | Resultado final |

**Nota:** Los 5 primeros ratios aportaron +0.008 de AUC. Añadir más features no mejoró los resultados (diferencias de 0.0002, dentro del ruido), así que se conservó el conjunto más simple.
## Variables más importantes
![Importancia de variables](ImportanciaDeVariables.png)

## Qué no funcionó
- Ensemble de los tres modelos: no superó a LightGBM solo.
- Variantes de EXT_SOURCE (min, max, std, productos): sin mejora.

## Limitaciones
- Solo se usó `application_train`; las tablas auxiliares podrían subir el AUC.
- El conjunto de validación se usó varias veces, lo que explica la brecha con Kaggle.
