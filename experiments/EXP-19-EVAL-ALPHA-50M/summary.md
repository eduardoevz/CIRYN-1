# EXP-19-EVAL-ALPHA-50M

- Commit: `e3a860e86469a7b67a4ba4a55abd0ddd50038669`
- `model.safetensors` SHA-256: `236c7afcd6e27b3fb5bb3bc880f171b9554bb49c96b3b68d7a54ea81fbf1c10e`
- Paso global: `15,023`
- Tokens entrenados: `984,547,328`

## Perplejidad

| Split | Idioma | PPL | IC 95 % | Bloques |
| :-- | :-- | --: | :-- | --: |
| v1 | es | 25.0501 | 24.2492–25.8775 | 512 |
| v1 | en | 26.5877 | 25.8087–27.3903 | 512 |
| v2 | es | 22.4564 | 22.2589–22.6557 | 4937 |
| v2 | en | 24.3319 | 24.0968–24.5692 | 5053 |

## Criterio 4

- tokens_exactos: PASA
- v1_ppl_es: PASA
- v1_ic95_es: PASA
- v2_banda_es: PASA
- v1_ppl_en: PASA
- v1_ic95_en: PASA
- v2_banda_en: PASA
- idioma: PASA
- sin_respuestas_vacias: PASA
- rep_4: PASA
- distinct_2: PASA

- idioma correcto: `20/20`
- respuestas vacías: `0`
- rep-4 medio: `0.0008`
- distinct-2 medio: `0.9825`

- coherencia (revisión humana): APROBADA CON OBSERVACIONES (Owen, 2026-12-28)
- notas de la revisión: Gramática fluida y en el idioma correcto en 20/20; se mantiene en el tema al inicio. Errores factuales frecuentes y desvíos de tema a mitad de la continuación (p. ej. muestras 10, 14, 19), esperados en un modelo base de 50M sin SFT. En inglés se perciben más desvíos, en línea con su PPL ligeramente mayor. Cortes a mitad de frase por max_new_tokens=64 del protocolo.

## Muestras (muestreo controlado)

### 1. [es] La fotosíntesis es un proceso biológico mediante el cual las plantas

````text
 se transforman en materia orgánica. El oxígeno y el hidrógeno son moléculas que permiten una conversión de electrones a otros elementos para formar sustancias orgánicas.
- La fotosíntesis estudia cómo los átomos de la naturaleza interactúan con los químicos, para lo cual se hace referencia a las propiedades del agua en el agua:

````

### 2. [es] El sistema solar está formado por el Sol y los planetas que

````text
 orbitan en la Tierra. Es una zona de gran actividad, por tanto es el responsable de todo el sistema solar.

Las estrellas que se encuentran a bordo del sistema solar (Gliese) son muy parecidas al sistema planetario, pero no están formadas por estrellas sino que tienen forma esférica.

F
````

### 3. [es] La Revolución Industrial transformó profundamente la economía europea porque

````text
 se convirtió en el principal mercado de trabajo, a partir del cual las grandes empresas se beneficiaron de la crisis. La revolución industrial cambió el curso del mundo y, desde entonces, el capitalismo ha cambiado radicalmente.
En la historia de la humanidad hay una crisis que puede ser vivida por los humanos en dos
````

### 4. [es] En programación informática, un algoritmo eficiente permite resolver problemas

````text
 complejos y complejos de manera que la mayoría de los usuarios interactúen con su entorno. La programación básica es una herramienta para el desarrollo del software o un programa de desarrollo de aplicaciones, de tal forma que se pueda ejecutar cualquier aplicación en cualquier ordenador.
La programación básica es un proceso lógico y de desarrollo continuo que
````

### 5. [es] El agua es una molécula compuesta por hidrógeno y oxígeno que

````text
 se encuentra en el interior de la atmósfera. Una parte de ese gas (la sal) contiene hidrógeno, pero un otro elemento (una sustancia química), como es el caso de las sales de polisacárido de carbonato de calcio.

Debido a su nombre, esta sustancia es un grupo de sustancias quím
````

### 6. [es] La historia de América Latina durante el siglo XIX estuvo marcada por

````text
 la guerra civil, los problemas económicos y sociales que la economía argentina crecía hasta entonces. Pero a pesar de ello, las causas del deterioro económico fueron siempre muy diversas: el crecimiento de la población en las provincias; el aumento del desempleo; la división social de la gente; la aparición de conflictos sociales y
````

### 7. [es] Los océanos cubren la mayor parte de la superficie terrestre y

````text
 el 50 % del agua que rodea al planeta. Esta capa del mar se denomina “nueve cuernos” o “tres cuernos”.
El agua dulce es considerada una fuente de calor, pero los científicos han descubierto que el océano es un tipo de vapor de agua muy frío.
En su investigación, el
````

### 8. [es] Una red neuronal artificial aprende patrones a partir de datos cuando

````text
 se observan los cambios y variaciones en la intensidad de los mismos.
Un análisis de datos es un proceso que consiste en realizar una aproximación del modelo matemático, como por ejemplo la cuantificación de la probabilidad de selección o el cálculo de las probabilidades, de tal manera que las decisiones son controladas.
````

### 9. [es] La medicina moderna ha logrado aumentar la esperanza de vida gracias a

````text
 la investigación, aunque actualmente se están descubriendo los mejores tratamientos para el cáncer, según un estudio realizado por su doctor y profesor en la Universidad de California. "El estudio, que comenzó con los resultados de 2000 mujeres de todo el mundo, reveló que los hombres no tenían ningún riesgo para desarrollar cáncer", concl
````

### 10. [es] En una pequeña ciudad costera, al caer la tarde, los pescadores

````text
 se sumergieron en la arena. Se cree que estos animales, por lo menos en un millón de años, estaban formados por una gran cantidad de ballenas, mientras que en el fondo no se pensaba que podrían haber sido animales con la mayor parte de ellos.
"El descubrimiento de las ballenas se hizo
````

### 11. [en] Photosynthesis is a biological process through which green plants

````text
 convert water into carbon dioxide. This process is known as carbon dioxide.
A carbon dioxide is the first chemical compound in our society, but it can also have a major role in the development of healthcare. We must be aware that carbon dioxide is one of the most important natural substances in our planet and that carbon dioxide is
````

### 12. [en] The solar system consists of the Sun and the celestial bodies that

````text
 are composed of stars and planets. The sun’s rays provide us with a special kind of radiation that can be used to make up the solar system.
When it comes to the human body, most people have been in an area where they had no access to sunlight or the most efficient way to do them. These
````

### 13. [en] The Industrial Revolution profoundly transformed the European economy because

````text
 it was not only the means of production, but also the development and consumption of raw materials. In this way, industrial revolution brought about a new generation of industrialized nations.
Following this new revolution, the British Empire entered the Industrial Revolution in 1788 as an example to which industrialists would have many ideas of
````

### 14. [en] In computer programming, an efficient algorithm makes it possible to

````text
 run a program. As with all programming languages, this is very easy and requires extensive computation. If you need an implementation of algorithms that are used for optimizing data, you can do so by modifying the structure of the code.
Let’s look at some examples of how you can use LEDs
````

### 15. [en] Water is a chemical molecule composed of hydrogen and oxygen that

````text
 can be used to produce chemicals. In this context, the water molecule is known as water. Water molecules are formed when molecules (such as water) get into a water column through a process called an oxidation reaction.

Another way water molecules work in water involves the creation or removal of water by a group of
````

### 16. [en] The history of scientific discovery in the twentieth century was shaped by

````text
 the pace and variety of technological advancements, particularly in the late 1960s. Around this period, scientists like William F. Dobbs were developing new tools to measure the progress made by natural processes across time, with a focus on measuring the effects of various chemical reactions (such as oxygen
````

### 17. [en] Oceans cover most of the Earth's surface and play a vital role in

````text
 water management, which is important for both species' wellbeing and overall health. This includes nutrients necessary for optimal conditions such as acidity, nutrient availability, moisture absorption, and oxygen supply. By studying this food source, we can gain insights into how diverse ecosystems contribute to maintain
````

### 18. [en] An artificial neural network learns statistical patterns from data when

````text
 a set of data is executed. In other words, it tells us the structure of our data to be executed in Python.

Here's how we can use this library to perform complex computations:

```python
import numpy as np

def create_state_net
````

### 19. [en] Modern medicine has significantly increased human life expectancy through

````text
 the use of mass media (such as Twitter, Facebook and Instagram) in hospitals. In 2009, 2,000 Americans died, and around 20,000 people died due to disease or death.
Breastfeeding is a common food and healthy diet that can help you to maintain
````

### 20. [en] In a quiet coastal village at sunset, the local fishermen

````text
 found themselves standing outside their borders. As they walked through the water, they saw strange creatures scattered across the ocean. One of them looked up from behind a large group of fish. "It's like there was no fish here!" he began.

Curious, Emily asked,
````
