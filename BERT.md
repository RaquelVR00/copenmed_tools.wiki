# BERT
Bidirectional Encoder Representations from Transformers, es un sistema basado en la inteligencia artificial (IA). El sistema fue desarrollado para ayudar a Google Search en las tareas de comprensión del lenguaje natural (NLP), de este modo, Google es capaz de comprender mejor el lenguaje utilizado habitualmente por las personas. COpenMed pretende acercar la información médica al usuario utilizando un lenguaje más común, por lo que los objetivos que cumple BERT están en consonancia con lo que se desea en esta web.

BERT es bidireccional, como su nombre indica, porque analiza la frase en dos direcciones. Esta tarea se lleva a cabo mediante una técnica novedosa denominada LM enmascarada (MLM). Esta tarea analiza las palabras anteriores y posteriores a una palabra clave permitiendo comprender en profundidad el contexto de las frases. Da prioridad a la intención de búsqueda sobre las palabras clave.

Este sistema se ha utilizado como método de preentrenamiento para la red neuronal de clasificación que se utilizará más adelante. El código de BERT se ha modificado utilizando Spyder, python 3.7, para adaptarlo al propósito previsto. A continuación, el código se ha ejecutado utilizando Google Colab para emplear el uso de las GPU.

BERT es conceptualmente sencillo y empíricamente potente. Consta de dos etapas: preentrenamiento y ajuste. En este trabajo sólo hemos hecho uso de la etapa de preentrenamiento. 
Durante el preentrenamiento, el modelo se entrena con datos no etiquetados, a este tipo de aprendizaje se le denomina aprendizaje no supervisado. El preentrenamiento consta de dos tareas. Tarea uno, LM enmascarado y tarea dos, Predicción de la siguiente frase (NSP). 

* La tarea MLM enmascara un porcentaje de los tokens de entrada de forma aleatoria, y luego predice esos tokens enmascarados. Los vectores ocultos finales correspondientes a los tokens enmascarados se introducen en un sofmax de salida sobre el vocabulario. Durante este preentrenamientos hemos enmascarado más del 15% al azar. Las palabras enmascaradas se predecirán posteriormente con pérdida de entropía cruzada. Todas estas técnicas serán explicadas posteriormente.

La obtención de los ficheros de entrada de este modelo serán explicados en el apartado “inputs iniciales”. La entrada de este modelo debe ser una frase. Bert utiliza un vocabulario de tokens, para calcular las tareas MLM. En este vocabulario de símbolos podemos encontrar: [CLS] representa un token de clasificación especial y se coloca al principio de la frase. [SEP] separa las frases, se coloca al final de las mismas. [UNK] se refiere al token no conocido, [MASK] reemplaza las palabras clave de las que sacaremos el contexto, [PAD] se utiliza para ajustar la frase al tamaño que se ha especificado que deben tener las frases de entrada, si la frase es más corta de lo esperado, se añade [PAD] para alcanzar la longitud deseada.

BERT utiliza Transformer. Transformer es un mecanismo capaz de aprender las relaciones contextuales entre las palabras. Transformer ofrece diferentes mecanismos. BERT utiliza el mecanismo Transformer como un codificador que lee el texto de entrada y lo convierte en un vector. 

Transformer lee toda la secuencia de palabras a la vez, por lo que se considera bidireccional, aprende el contexto de una palabra basándose en todo su entorno (izquierda y derecha). Este método utiliza como entrada una secuencia de tokens, éstos se convierten en vectores y luego se procesan en la red neuronal. La salida es una secuencia de vectores de tamaño H, cada uno de los cuales corresponde a un token.

El transformador como codificador tiene dos capas: autoatención y retroalimentación. La autoatención es el método que permite reformular la representación de una palabra, basándose en todas las demás palabras de la frase.

La función de activación Softmax es la función de activación de este modelo.  Esta función convierte un vector de números en un vector de probabilidades, donde las probabilidades de cada valor son proporcionales a la escala relativa de cada valor en el vector (ver Figura 8).

La pérdida de entropía cruzada se utiliza para ajustar los pesos del modelo durante el entrenamiento. El objetivo es minimizar la pérdida, cuanto menor sea ésta, mejor será el modelo. Un modelo perfecto tiene una pérdida de entropía cruzada de 0. La función de entropía cruzada se define como H(P,Q), donde P es la distribución objetivo y Q es la aproximación de la distribución objetivo (véase la figura 9).

El objetivo de la entropía cruzada es tomar las probabilidades de salida (P) y medir la distancia a los valores de verdad (véase la figura 10). La fórmula del error, mostrada en la figura 10, aplica el algoritmo de forma que cuanto más cerca esté la salida de 1, menor será el error, y cuanto más cerca esté la salida de 0, mayor será el 

La tarea NSP no se utiliza en este preentrenamiento, ya que sólo generamos una frase por entidad. Esta parte de preentrenamiento es la más cara de la parte de cálculo de BERT.

## Inputs inciales
Estos ficheros se pueden volver a generar en caso de que sea necesario, con el fin de aumentar el número de entidades para entrenar la red. Esto será necesario en un futuro ya que la base de datos de COpenMed aún está siendo completada.
Para volver a ejecutarlos, se debe descargar la base de datos actualizada y ejecutar el código randomWalk0001.py. La ejecución de este código debe llevarse acabo en Anaconda Spyder o cualquier sistema que permita la ejecución de código Python.
Se puede especificar la longitud de los caminos y el número de caminos que se generaran para cada entidad en la última línea de código. El primer número se refiere al número de caminos aleatorios que deseamos generar para cada entidad, el segundo número se refiere a la longitud del camino que deseamos generar.
__randomWalk.randomWalkAllNodes("randomWalk",100,30)__
La ejecución de este código dará como resultado distintos ficheros de salida
* “randomWalk_walks”
	Para cada entidad se generará un fichero tipo “random_walksXX”.  Estos ficheros de texto contienen, como su propio nombre indica, caminos aleatorios entre entidades. Estos caminos aleatorios tienen una longitud de 30 entidades. En cada “.txt” podemos encontrar 100 caminos aleatorios de longitud 30 de la entidad seleccionada. Estos ficheros se pueden encontrar en la carpeta “random” dentro de la carpeta “inputs”.
* “Vocab”
	Se ha generado un fichero “.txt” con nombre “vocab”, este fichero es necesario para mapear cada WordPiece a una Word id. Este fichero contiene las LM MASK necesarias, y el nombre de cada entidad y relación. En total este vocabulario contiene 9380 palabras. Este fichero se puede encontrar en la carpeta “inputs”.

## Programas necesarios
Para la ejecución de este preentreno necesitamos usar:
 Google Colab. Google Colab, es un producto de Google Research. Permite a cualquier usuario escribir y ejecutar código arbitrario de Python en el navegador. Es especialmente adecuado para tareas de aprendizaje automático, análisis de datos y educación. Nos ofrece el uso de TPU y GPU lo que facilita y lo hace un entorno adecuado para este proceso.

## Comienzo del preentreno
Antes de comenzar el preentreno es necesario cargar en una carpeta de Google Drive, todos los ficheros de código y la carpeta que contiene los inputs para realizar el preentreno.  Todos los ficheros necesarios se encuentran dentro de la carpeta “código”, todos los ficheros de entrada necesarios se encuentran en la carpeta “inputs”. Una vez realizada esta tarea, se puede proceder a la ejecución del código contenido en el fichero “Ejecution.iybn”. En este fichero ipybn se encuentran 5 celdas.

### 1º celda
Para poder acceder a Google drive debemos establecer una conexión. 
Esta conexión permitirá acceder al contenido que tenemos en nuestro drive.

_from google.colab import drive_
_drive.mount('/content/gdrive')_

Las librerías necesarias para la ejecución del código también deben ser establecidas con sus versiones especificas

_%tensorflow_version 1.x_
_!pip install -U numpy==1.19.5_

Para la ejecución del código pulsamos el botón play que se encuentra en el margen izquierdo, esta ejecución abrirá una ventana donde se nos solicitará permiso para acceder a nuestro contenido de drive. Después de aceptar, se cargan las librerías y será necesario realizar una segunda ejecución de esta celda. Cada vez que accedamos al fichero, Google nos esta asignando una CPU/GPU/TPU dependiendo de nuestra especificación sobre el entorno de ejecución que deseemos. Como se nos esta asignando una CPU/TPU/GPU distinta cada vez que accedemos, deberemos ejecutar este paso cada vez que lo abramos, nos desconectemos del entorno o nos conectemos a un nuevo entorno de ejecución.

### 2º Celda
En esta celda comenzaremos con la ejecución de código necesaria para obtener el preentreno de nuestra red neuronal. Este paso recibe todos los ficheros de texto de la carpeta “random” y genera un fichero de salida con extensión TFRECORD.
Los ficheros TFRECORD son ficheros que contienen secuencias de registros donde cada registro es una cadena de bytes. Son ficheros que permiten guardar secuencias desordenadas sin perder su orden original. Se puede entender como un contenedor de todas las muestras de datos que disponemos.
La línea contenida en esta celda, hace una llamada al fichero que contiene el código que se debe ejecutar seguida de las entradas necesarias para la ejecución del código.

_!python '/content/gdrive/MyDrive/colabnotebooks/Bert_COpenMed/create_pretraining_data.py' --input_file='/content/gdrive/MyDrive/colabnotebooks/Bert_COpenMed/random/*.txt' --output_file=/content/gdrive/MyDrive/colabnotebooks/Bert_COpenMed/tf_examples.tfrecord --vocab_file=/content/gdrive/MyDrive/colabnotebooks/Bert_COpenMed/randomWalk_vocab.txt --do_lower_case=True --max_seq_length=61 --max_predictions_per_seq=9 --masked_lm_prob=0.15 --random_seed=12345 --dupe_factor=5_

El comando !python sirve para ejecutar ficheros tipo “.py” debemos especificar la localización del fichero que deseamos ejecutar. Las entradas necesarias vienen especificadas a continuación. 

* --input_file Es la entrada donde se debe especificar la ruta para acceder a la carpeta random “…/*.txt” el “*” sirve para especificar que se cojan todos los ficheros que estén contenidos en la carpeta y finalicen con la extensión .txt
* --output_file Es donde se debe especificar la localización donde deseamos generar la salida del código
* --vocab_file Es la entrada donde se debe especificar la ruta para acceder al fichero de vocabulario
* --do_lower_case=True Este parametro debe estar especificado como “True” para determinar que no exista la distinción entre mayúsculas y minusculas
* --max_seq_length Este parámetro sirve para especificar la longitud de las frases contenidas en nuestros ficheros de texto. En este caso al contener caminos de longitud 30, las frases tendrán una longitud de 61, 30 entidades, 30 relaciones y la palabra que marca el final de frase <eol>
* --max_predictions_per_seq Este parámetro debe ser el resultado de la multiplicación max_seq_length*masked_lm_prob
* --masked_lm_prob Este parámetro sirve para especificar el porcentaje de palabras que deseamos enmascarar
* --random_seed
* --dupe_factor

### 3ºCelda
Una vez obtenido el fichero TFRECORD en el paso anterior, podemos proceder a la ejecución del preentreno. Este preentreno dará como resultado unos ficheros tipo .ckpt donde encontraremos los índices de los pesos que se han usado. 

_!python '/content/gdrive/MyDrive/colabnotebooks/Bert_COpenMed/run_pretraining.py' --input_file=/content/gdrive/MyDrive/colabnotebooks/Bert_COpenMed/tf_examples.tfrecord --output_dir=/content/gdrive/MyDrive/colabnotebooks/Bert_COpenMed/pretraining_output2.txt --do_train=True --do_eval=True --bert_config_file=/content/gdrive/MyDrive/colabnotebooks/Bert_COpenMed/bert_config.json --train_batch_size=8 --max_seq_length=61 --max_predictions_per_seq=9 --num_train_steps=20 --num_warmup_steps=10 --learning_rate=2e-5_

Las entradas necesarias para la ejecución del entreno se explicarán a continuación
* --input_file Directorio donde se encuentra el fichero TFRECORD generado con el código anterior
* --output_dir Directorio donde deseamos obtener las salidas del preentreno
* --do_train Este parámetro debe ser True si queremos realizar el entreno
* --do_eval Este parámetro debe ser True si queremos realizar la evaluación del entreno
* --bert_config_file Directorio donde se localiza el bert_config_file. Es un fichero que contiene la descripción de cómo se realiza el preentreno (número de máscaras usadas, tamaño de vocabulario..etc)
* --train_batch_size Es el número de “batch” que queremos usar. El entreno de redes neuronales se suele realizar usando diferentes muestras de todos los datos, para ir modificando los pesos, en vez de usar todos los datos de una vez
* --max_seq_lenth Este parámetro debe ser idéntico al usado en el paso anterior
* --max_predictions_per_seq Este parámetro debe ser idéntico al usado en el paso anterior
* --num_train_steps Este parámetro indica el número de veces que queremos realizar este proceso hasta ajustar los pesos
* --num_warmup_steps Este parámetro indica el número de veces que deseamos realizar los pasos de iniciación del preentreno
* --learning_rate Este parámetro indica la longitud de salto que se puede realizar entre pesos a la hora de modificarlos

### 4ºCelda 
Una vez finalizado el preentreno podemos proceder a la extracción de los embedings contextuales preentrenados. Estos ficheros tipo “.npy” son representaciones de cada token generado en las hidden layers en el modelo prenetrenado. Esta ejecución generará un embeding para cada entidad 

_!python '/content/gdrive/MyDrive/colabnotebooks/Bert_COpenMed/extract_features.py' --input_file='/content/gdrive/MyDrive/colabnotebooks/Bert_COpenMed/random/*.txt' --vocab_file=/content/gdrive/MyDrive/colabnotebooks/Bert_COpenMed/randomWalk_vocab.txt --bert_config_file=/content/gdrive/MyDrive/colabnotebooks/Bert_COpenMed/bert_config.json --init_checkpoint=/content/gdrive/MyDrive/colabnotebooks/Bert_COpenMed/pretraining_output/model.ckpt-0.index --layers=-1 --max_seq_length=61 --batch_size=8_

Las entradas necesarias para la ejecución se explicarán a continuación:
* --input_file Direcotiro donde se encuentran los ficheros de texto que contienen los caminos aleatorios
* --vocab_file Directorio donde se encuentra el vocabulario
* --bert_config_file Directorio donde se encuentra el fichero de configuración
* --init_checkpoint Directorio donde se encuentra el fichero chekpoint que deseamos usar. Obtenido en el paso anterior
* --layers En este caso solo nos interesa la última layer, layer -1. Esta layer contiene el token SEP
* --max_seq_length Este parámetro debe ser idéntico a los pasos anteriores
* --batch_size tamaño del batch que deseamos usar






