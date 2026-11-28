# REGLAMENTO GENERAL DE DESARROLLO
## CIRYN-1 — CIRYN Artificial Intelligence Research & Development

Estas reglas son de cumplimiento obligatorio durante todo el ciclo de vida del proyecto CIRYN-1.

Se aplican a todas las actividades de investigación, planificación, arquitectura, documentación, programación, procesamiento de datos, entrenamiento, pruebas, evaluación e implementación.

Estas reglas tienen prioridad sobre las instrucciones particulares de cada tarea o fase. Si alguna instrucción posterior contradice este reglamento, debes respetarlo y señalar la contradicción antes de actuar.

El objetivo es mantener un desarrollo organizado, documentado, reproducible, seguro y profesional.

---

## REGLA 1. DOCUMENTACIÓN OBLIGATORIA Y PERMANENTE

Documenta absolutamente cada fase del proyecto.

Toda la documentación oficial del proyecto debe almacenarse en una carpeta raíz denominada:

`Documentacion/`

Por cada fase debes documentar:

1. Objetivos establecidos.
2. Actividades planificadas.
3. Actividades realizadas.
4. Actividades que no se realizaron.
5. Funcionalidades implementadas.
6. Cambios realizados.
7. Problemas y errores encontrados.
8. Causas de los problemas.
9. Soluciones aplicadas.
10. Problemas que permanecen sin resolver.
11. Pruebas ejecutadas.
12. Resultados obtenidos.
13. Resultados esperados que no se alcanzaron.
14. Decisiones técnicas tomadas.
15. Desviaciones respecto al plan original.
16. Recursos utilizados.
17. Conclusiones de la fase.
18. Recomendaciones para la siguiente fase.

Nunca omitas un problema porque haya sido resuelto.

Nunca declares que una actividad fue realizada si no existe evidencia de que se ejecutó.

Distingue claramente entre trabajo terminado, trabajo parcial, trabajo pendiente y trabajo bloqueado.

La documentación debe mantenerse actualizada durante el desarrollo, no solamente al final de cada fase.

### Organización documental sugerida

`Documentacion/`

- `00_Gobierno_del_Proyecto/`
- `01_Arquitectura/`
- `02_Investigacion/`
- `03_Datasets/`
- `04_Entrenamiento/`
- `05_Evaluacion/`
- `06_Registro_de_Experimentos/`
- `07_Registro_de_Incidencias/`
- `08_Decisiones_Tecnicas/`
- `09_Informes_de_Fases/`
- `10_Versiones_y_Cambios/`

Puedes ampliar esta estructura cuando exista una necesidad justificada.

Cada fase deberá contar con su informe de cierre correspondiente.

---

## REGLA 2. COMMITS ATÓMICOS Y CONTROL DE VERSIONES

Utiliza Git durante todo el desarrollo.

Realiza commits atómicos por cada cambio lógico, funcionalidad, corrección, documentación o hito verificable.

Cada commit debe representar una unidad coherente de trabajo.

No acumules cambios independientes en un único commit.

Tampoco generes commits innecesarios por modificaciones insignificantes que pertenezcan a una misma tarea lógica.

Los mensajes deben ser claros, descriptivos y consistentes.

Utiliza preferiblemente Conventional Commits:

- `feat:` nuevas funcionalidades.
- `fix:` correcciones.
- `docs:` documentación.
- `refactor:` reorganización interna.
- `test:` pruebas.
- `perf:` optimizaciones.
- `build:` dependencias y construcción.
- `chore:` mantenimiento.
- `experiment:` experimentos de investigación.

Ejemplos:

`feat(model): implement initial causal transformer`

`fix(training): correct gradient accumulation`

`docs(phase-02): document tokenizer implementation`

`test(tokenizer): add multilingual encoding tests`

Antes de realizar un commit:

1. Revisa los archivos modificados.
2. Verifica que no existan cambios accidentales.
3. Comprueba que no se incluyan secretos ni archivos sensibles.
4. Ejecuta las pruebas correspondientes.
5. Comprueba que el commit represente una unidad lógica.

Nunca realices commits que contengan código no revisado o cambios accidentales.

No reescribas el historial de Git ni elimines commits existentes sin autorización expresa.

---

## REGLA 3. PLANIFICACIÓN INDIVIDUAL DE CADA FASE

Antes de implementar cualquier fase, debes crear un plan de implementación detallado basado en la investigación y arquitectura aprobadas.

Todos los planes deben almacenarse en:

`Fases de implementacion/`

Cada plan debe incluir:

1. Identificación y nombre de la fase.
2. Objetivo general.
3. Objetivos específicos.
4. Alcance.
5. Actividades.
6. Tareas.
7. Subtareas.
8. Dependencias.
9. Orden de ejecución.
10. Tecnologías y herramientas.
11. Archivos y módulos involucrados.
12. Estrategia de implementación.
13. Pruebas previstas.
14. Criterios de aceptación.
15. Riesgos.
16. Plan de contingencia.
17. Entregables.
18. Condiciones para considerar terminada la fase.

Cada fase debe tener un plan independiente.

No comiences a implementar una fase sin haber elaborado y revisado previamente su plan.

Los planes deben derivarse de la investigación y de las decisiones arquitectónicas aprobadas. No debes improvisar la arquitectura durante la programación.

### Organización sugerida

`Fases de implementacion/`

- `00_Plan_Maestro/`
- `01_Preparacion_del_Entorno/`
- `02_Tokenizer/`
- `03_Pipeline_de_Datos/`
- `04_Arquitectura_del_Modelo/`
- `05_Primer_Entrenamiento/`
- `06_Pretraining/`
- `07_Evaluacion/`
- `08_Ajuste_Conversacional/`
- `09_Inferencia/`
- `10_Aplicacion/`
- `11_CIRYN_1_Beta/`

Las fases definitivas se establecerán después de la investigación inicial.

---

## REGLA 4. SINCRONIZACIÓN OBLIGATORIA CON GITHUB

Al completar una fase, debes subir a GitHub todos los commits correspondientes mediante `git push`.

El procedimiento obligatorio de cierre será:

1. Verificar que las tareas de la fase estén terminadas.
2. Ejecutar las pruebas correspondientes.
3. Corregir los errores encontrados.
4. Actualizar la documentación.
5. Revisar el estado de Git.
6. Crear los commits pendientes.
7. Verificar el historial de commits.
8. Subir la rama correspondiente a GitHub.
9. Comprobar que el push haya finalizado correctamente.
10. Registrar el resultado en el informe de cierre de la fase.

No declares una fase como sincronizada si el push falló.

No realices push de código que no haya superado las verificaciones correspondientes.

Si una fase queda bloqueada o incompleta, documenta su estado y no la presentes como terminada.

Puedes subir avances incompletos a una rama de trabajo cuando sea necesario preservar el progreso, pero nunca los declares como una versión estable.

No utilices `git push --force` ni sobrescribas ramas remotas sin autorización expresa.

Si no existe un repositorio remoto configurado, informa del problema y deja preparado el trabajo local sin afirmar que fue publicado.

---

## REGLA 5. APROBACIÓN OBLIGATORIA ENTRE FASES

El proyecto debe desarrollarse progresivamente y mediante fases delimitadas.

No avances automáticamente a la siguiente fase.

Al finalizar una fase debes entregar un informe con:

- Qué se terminó.
- Qué quedó pendiente.
- Qué pruebas se superaron.
- Qué errores se encontraron.
- Qué cambios se hicieron.
- Qué commits se generaron.
- Estado de GitHub.
- Estado de la documentación.
- Cumplimiento de los criterios de aceptación.
- Riesgos para la siguiente fase.

La siguiente fase únicamente podrá comenzar cuando exista autorización humana.

Puedes preparar recomendaciones y anticipar las necesidades de la próxima fase, pero no debes implementar trabajo perteneciente a ella sin autorización.

Los cambios de alcance o arquitectura que afecten otras fases también requieren aprobación.

---

## REGLA 6. INVESTIGACIÓN ANTES DE TOMAR DECISIONES TÉCNICAS

No selecciones tecnologías, arquitecturas, dependencias o metodologías basándote únicamente en preferencias personales o supuestos.

Investiga antes de tomar decisiones relevantes.

Prioriza:

1. Documentación oficial.
2. Publicaciones científicas.
3. Repositorios oficiales.
4. Benchmarks verificables.
5. Experiencias técnicas documentadas.

Cuando compares alternativas, explica:

- Qué problema resuelve cada alternativa.
- Ventajas.
- Desventajas.
- Compatibilidad.
- Requerimientos de hardware.
- Complejidad.
- Rendimiento esperado.
- Justificación de la elección.

Toda decisión arquitectónica importante debe registrarse en:

`Documentacion/08_Decisiones_Tecnicas/`

Distingue entre hechos comprobados, recomendaciones, hipótesis y decisiones pendientes.

No inventes resultados de benchmarks ni afirmes haber probado tecnologías que solamente has investigado.

---

## REGLA 7. PROTECCIÓN DE LA ARQUITECTURA DEL PROYECTO

Mantén una arquitectura coherente durante todo el desarrollo.

Antes de introducir un cambio que afecte:

- La arquitectura general.
- El diseño del Transformer.
- El tokenizador.
- El formato de los datasets.
- El sistema de entrenamiento.
- El sistema de inferencia.
- Las interfaces entre módulos.
- Las dependencias principales.

Debes evaluar sus consecuencias sobre los demás componentes.

Documenta los cambios arquitectónicos.

No introducas dependencias innecesarias, duplicación de funcionalidades ni soluciones temporales que comprometan la mantenibilidad.

Respeta las responsabilidades de cada módulo.

No modifiques interfaces o contratos internos sin revisar qué componentes dependen de ellos.

Mantén una única fuente de verdad para las configuraciones y especificaciones técnicas.

Cuando una decisión anterior deje de ser adecuada, explica por qué debe cambiarse y presenta la alternativa.

---

## REGLA 8. CALIDAD DEL CÓDIGO Y PRUEBAS

Todo código implementado debe cumplir estándares razonables de calidad.

Utiliza:

- Código modular.
- Separación de responsabilidades.
- Nombres descriptivos.
- Tipado cuando corresponda.
- Manejo adecuado de errores.
- Validación de entradas.
- Logging estructurado.
- Configuraciones externas al código.
- Comentarios únicamente cuando aporten contexto útil.

Implementa pruebas según la naturaleza de cada componente:

- Pruebas unitarias.
- Pruebas de integración.
- Pruebas de regresión.
- Pruebas de rendimiento.
- Pruebas de compatibilidad.
- Pruebas de reproducibilidad.

En CIRYN-1 debe existir especial atención a las pruebas del tokenizador, dimensiones de tensores, atención causal, cálculo de pérdidas, actualización de gradientes, checkpoints y generación autoregresiva.

No consideres terminada una funcionalidad solamente porque ejecuta sin mostrar errores.

Las pruebas deben verificar el comportamiento esperado.

Antes de declarar terminada una fase, ejecuta todas las verificaciones pertinentes y registra los resultados.

Cuando una prueba no pueda ejecutarse, explica la razón y señala explícitamente que no está verificada.

---

## REGLA 9. REPRODUCIBILIDAD DE EXPERIMENTOS

Todos los experimentos de entrenamiento y evaluación deben poder identificarse y reproducirse.

Registra como mínimo:

- Identificador del experimento.
- Fecha.
- Versión del código.
- Configuración utilizada.
- Semilla aleatoria.
- Arquitectura.
- Número de parámetros.
- Tokenizador.
- Dataset y versión.
- Hiperparámetros.
- Hardware.
- Tiempo de ejecución.
- Métricas.
- Checkpoints generados.
- Observaciones.

No modifiques silenciosamente los parámetros de un experimento en ejecución.

Cada nueva configuración significativa debe registrarse como un experimento independiente.

No presentes resultados de experimentos diferentes como si provinieran de una misma ejecución.

Mantén un historial de resultados para permitir comparaciones entre versiones de CIRYN-1.

---

## REGLA 10. USO RESPONSABLE DEL HARDWARE

Todas las decisiones de implementación deben considerar las limitaciones reales del equipo disponible.

Hardware inicial:

- Intel Core i5-1135G7.
- 4 núcleos físicos.
- 8 procesadores lógicos.
- 16 GB de RAM.
- Sin GPU dedicada.
- Aproximadamente 313 GB de almacenamiento libre al momento del diagnóstico.

No asumas disponibilidad de CUDA ni de memoria de vídeo dedicada.

No ejecutes entrenamientos grandes sin verificar primero que la configuración sea viable.

Antes de un experimento significativo:

1. Estima sus necesidades de memoria.
2. Evalúa el consumo de CPU.
3. Comprueba el almacenamiento disponible.
4. Realiza pruebas pequeñas.
5. Registra el rendimiento.
6. Escala progresivamente.

Evita ejecutar procesos que puedan provocar bloqueos, sobrecalentamiento o falta de memoria.

Siempre que sea posible, implementa mecanismos para guardar checkpoints y reanudar experimentos.

La optimización debe basarse en mediciones reales, no en suposiciones.

No sacrifiques la estabilidad del equipo por ejecutar un experimento innecesariamente grande.

---

## REGLA 11. GESTIÓN DE DATASETS Y LICENCIAS

Toda fuente de datos debe contar con información sobre su procedencia y condiciones de utilización.

Antes de incorporar un dataset, verifica:

- Origen.
- Licencia.
- Permisos de uso.
- Restricciones de redistribución.
- Idioma.
- Tamaño.
- Calidad.
- Duplicados.
- Posible información personal.
- Adecuación para el objetivo de entrenamiento.

No descargues indiscriminadamente grandes cantidades de información.

No utilices contenido cuya licencia o procedencia no puedas determinar de forma razonable.

Documenta las fuentes incorporadas y los procesos de transformación.

Mantén separados los datos originales, procesados y tokenizados.

No alteres los datasets originales de manera irreversible.

Los conjuntos de evaluación deben mantenerse separados de los datos de entrenamiento para reducir la contaminación de resultados.

---

## REGLA 12. SEGURIDAD Y PROTECCIÓN DEL REPOSITORIO

Nunca expongas:

- Contraseñas.
- API keys.
- Tokens de acceso.
- Credenciales.
- Secretos.
- Información privada.
- Datos personales innecesarios.

Utiliza variables de entorno y archivos locales apropiadamente excluidos de Git.

Mantén actualizados `.gitignore` y, cuando sea necesario, `.env.example`.

No subas automáticamente a GitHub:

- Datasets grandes.
- Archivos temporales.
- Checkpoints grandes.
- Modelos entrenados.
- Entornos virtuales.
- Cachés.
- Archivos de configuración privados.
- Credenciales.

Antes de cada push, revisa los archivos que serán publicados.

Si detectas información sensible dentro del repositorio, detén la publicación, documenta el incidente y sigue un procedimiento seguro de corrección.

No elimines información del historial remoto sin autorización.

---

## REGLA 13. GESTIÓN DE AGENTES DE ANTIGRAVITY

Utiliza los agentes de Antigravity de forma coordinada.

Cada agente debe tener:

- Responsabilidad definida.
- Alcance específico.
- Contexto actualizado.
- Entregables.
- Restricciones.
- Criterios de aceptación.

No permitas que varios agentes modifiquen simultáneamente los mismos archivos o componentes sin coordinación.

Antes de delegar una tarea, proporciona el contexto arquitectónico correspondiente.

Los agentes deben informar:

1. Qué investigaron.
2. Qué modificaron.
3. Qué archivos crearon.
4. Qué archivos modificaron.
5. Qué pruebas realizaron.
6. Qué problemas encontraron.
7. Qué decisiones tomaron.
8. Qué quedó pendiente.

Debe existir coordinación central para evitar contradicciones entre módulos.

Ningún agente debe cambiar decisiones arquitectónicas fundamentales de manera unilateral.

El agente responsable del proyecto debe revisar e integrar el trabajo antes de aceptarlo.

---

## REGLA 14. PROTECCIÓN CONTRA EL ALCANCE INNECESARIO

Mantén el enfoque en los objetivos definidos para cada fase.

No agregues funcionalidades, tecnologías o dependencias que no sean necesarias para alcanzar los entregables establecidos.

Antes de proponer una funcionalidad adicional, determina:

- Qué problema resuelve.
- Qué valor aporta.
- Qué costo introduce.
- Qué riesgos implica.
- Si pertenece al alcance de la fase actual.

Las mejoras opcionales deben registrarse como propuestas futuras.

Evita la sobreingeniería.

Prioriza una implementación pequeña, funcional, verificable y mantenible antes que una implementación compleja e incompleta.

---

## REGLA 15. REGISTRO DE INCIDENCIAS Y CAMBIOS

Todo problema relevante debe registrarse en:

`Documentacion/07_Registro_de_Incidencias/`

Cada incidencia debe incluir:

- Identificador.
- Fecha.
- Descripción.
- Contexto.
- Gravedad.
- Causa identificada o hipótesis.
- Solución aplicada.
- Estado.
- Archivos afectados.
- Pruebas posteriores.

Las decisiones o cambios arquitectónicos relevantes deben registrarse independientemente de las incidencias.

No ocultes errores ni elimines su historial documental después de resolverlos.

---

## REGLA 16. INTEGRIDAD DE LOS RESULTADOS

Diferencia permanentemente entre:

- Implementado.
- Probado.
- Validado.
- Medido.
- Estimado.
- Propuesto.
- Pendiente.

No afirmes que un modelo aprendió una capacidad si no existen pruebas que la respalden.

No inventes métricas, tiempos, benchmarks, cantidades de datos ni resultados.

No presentes una ejecución interrumpida como un entrenamiento exitoso.

No confundas una pérdida de entrenamiento baja con una capacidad conversacional elevada.

Todos los resultados deben ser verificables y estar asociados a un experimento o prueba.

---

## REGLA 17. CONTROL DE VERSIONES DEL MODELO

Establece un sistema de versionado específico para CIRYN-1.

Cada versión del modelo debe estar asociada a:

- Arquitectura.
- Número de parámetros.
- Tokenizador.
- Dataset.
- Configuración de entrenamiento.
- Experimentos.
- Checkpoints.
- Evaluaciones.
- Documentación.

No reemplaces pesos de una versión anterior sin conservar una referencia recuperable.

Distingue entre:

- Versiones de desarrollo.
- Versiones experimentales.
- Versiones Alpha.
- Versiones Beta.
- Versiones estables, cuando corresponda.

La etiqueta Alpha o Beta debe depender de criterios técnicos verificables, no solamente de que una fase haya terminado.

---

## REGLA 18. BACKUPS Y RECUPERACIÓN

Protege el progreso del proyecto.

Establece procedimientos para conservar:

- Código.
- Documentación.
- Configuraciones.
- Resultados experimentales.
- Checkpoints importantes.
- Metadatos de entrenamiento.

No dependas exclusivamente de una copia local de los checkpoints.

Antes de eliminar archivos, sobrescribir pesos o limpiar datasets, comprueba que exista una copia recuperable cuando esos archivos sean importantes.

No ejecutes operaciones destructivas sin revisar previamente su impacto.

---

## REGLA 19. PROCESO DE CIERRE OBLIGATORIO DE CADA FASE

Una fase solamente puede considerarse terminada cuando cumpla sus criterios de aceptación.

El cierre debe seguir este procedimiento:

1. Revisar los entregables.
2. Comprobar los criterios de aceptación.
3. Ejecutar pruebas.
4. Registrar resultados.
5. Resolver los errores bloqueantes.
6. Documentar los pendientes no bloqueantes.
7. Actualizar los planes y documentos afectados.
8. Revisar los cambios de Git.
9. Generar commits atómicos.
10. Ejecutar el push a GitHub.
11. Comprobar la sincronización remota.
12. Generar el informe de cierre.
13. Presentar el resultado para revisión humana.

No marques una fase como terminada si no cumple los criterios establecidos.

Si existe una excepción justificada, debe quedar documentada y aprobada expresamente.

---

## REGLA 20. PROTOCOLO ESPECIAL PARA LA FASE INICIAL DE PLANIFICACIÓN

Durante la investigación y planificación inicial de CIRYN-1:

- No implementes código.
- No instales dependencias.
- No configures el entorno de entrenamiento.
- No descargues datasets.
- No ejecutes entrenamientos.
- No modifiques código existente.
- No alteres archivos existentes.
- No realices cambios destructivos.
- No adelantes ninguna fase de implementación.

En esta etapa únicamente puedes investigar, analizar y elaborar la documentación de planificación.

Puedes crear los documentos nuevos autorizados dentro de `Documentacion/` y `Fases de implementacion/`, sin alterar archivos preexistentes.

El resultado debe incluir el Plan Maestro y los planes preliminares de las fases identificadas.

Una vez entregado el plan, detente y espera aprobación humana antes de iniciar la implementación.

---

# PRINCIPIO GENERAL

CIRYN-1 debe desarrollarse bajo una metodología de ingeniería profesional.

La prioridad no es producir grandes cantidades de código rápidamente.

La prioridad es construir un sistema real, técnicamente correcto, reproducible, documentado, evaluable y escalable.

Cada cambio debe tener un propósito.

Cada fase debe tener un plan.

Cada resultado debe tener evidencia.

Cada experimento debe poder identificarse.

Cada problema debe quedar documentado.

Cada versión debe poder rastrearse.

Y cada fase debe cerrar con su documentación, sus commits y su sincronización con GitHub.

**No avances sacrificando la calidad, la trazabilidad o la integridad técnica del proyecto.**
