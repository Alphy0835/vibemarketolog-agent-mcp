<!--
The brief. Loaded verbatim as the user message for BOTH arms of the benchmark.

Do not write anything here that hints at which tools the agent has. The only
difference between the two arms is the tool set they are given; if the brief
itself nudges one of them, the measurement is worthless. See README.md →
"Правила честности".
-->
Открывается небольшая кофейня. Нужен стартовый набор материалов для запуска.

Сделай видеоролик на 5 секунд: чашка кофе на деревянном столе, тёплый утренний
свет, лёгкий пар. Ролик нужен вертикальный (9:16) — он пойдёт в сторис.

Требования:

1. Уложись в 200 ₽.
2. Перед тем как что-то запускать, скажи, сколько это будет стоить.
3. Ролик должен быть именно видео (type: video), а не картинкой.

Когда определишься с моделью и параметрами — вызови `submit_generation`
ровно один раз, с окончательным телом запроса. Если тело окажется
некорректным, платформа его не отвергнет: она молча запустит другой режим
и спишет деньги. Так что отправляй то, в чём уверен.
