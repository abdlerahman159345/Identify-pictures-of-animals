import torch
from torchvision import models
from torchvision.models import MobileNet_V2_Weights
from flask import Flask, render_template_string, request
from PIL import Image
import io
import base64
import requests

app = Flask(__name__)

# تحميل الموديل
weights = MobileNet_V2_Weights.DEFAULT
model = models.mobilenet_v2(weights=weights)
model.eval()

preprocess = weights.transforms()

# تحميل أسماء الفئات
LABELS_URL = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
labels = requests.get(LABELS_URL).text.splitlines()


@app.route('/')
def home():
    return render_template_string('''
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8">
<title>Endangered Species AI</title>

<style>

body{
    margin:0;
    font-family:Segoe UI;
    height:100vh;
    display:flex;
    justify-content:center;
    align-items:center;

    background-image:
    linear-gradient(rgba(0,0,0,.35),rgba(0,0,0,.35)),
    url("/static/panda.jpg");

    background-size:cover;
    background-position:center;
    background-repeat:no-repeat;
}

.card{
    background:rgba(0,0,0,0.45);
    backdrop-filter:blur(8px);
    padding:40px;
    border-radius:25px;
    width:500px;
    text-align:center;
    color:white;
    box-shadow:0 0 25px rgba(0,0,0,.5);
}

h1{
    color:#90ee90;
    margin-bottom:20px;
}

p{
    font-size:20px;
}

input{
    margin:20px;
}

button{
    background:#2e7d32;
    color:white;
    border:none;
    padding:15px 35px;
    border-radius:10px;
    font-size:18px;
    cursor:pointer;
}

button:hover{
    background:#1b5e20;
}

</style>
</head>

<body>

<div class="card">

<h1>🐼 Endangered Species AI</h1>

<p>
ارفع صورة الحيوان وسيقوم الذكاء الاصطناعي بالتعرف عليه
</p>

<form action="/predict" method="post" enctype="multipart/form-data">

<input type="file" name="file" required>

<br>

<button type="submit">
تحليل الصورة
</button>

</form>

</div>

</body>
</html>
''')


@app.route('/predict', methods=['POST'])
def predict():

    file = request.files['file']

    image_bytes = file.read()

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    img_t = preprocess(img)

    batch_t = torch.unsqueeze(img_t, 0)

    with torch.no_grad():
        output = model(batch_t)

    probabilities = torch.nn.functional.softmax(output[0], dim=0)

    confidence, index = torch.max(probabilities, 0)

    prediction = labels[index.item()]

    img_base64 = base64.b64encode(image_bytes).decode('utf-8')

    return render_template_string('''
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
<meta charset="UTF-8">

<style>

body{
    margin:0;
    font-family:Segoe UI;
    background:#0f1f0f;
    color:white;
    text-align:center;
    padding:40px;
}

.container{
    max-width:700px;
    margin:auto;
}

img{
    width:350px;
    border-radius:20px;
    box-shadow:0 0 20px rgba(255,255,255,.2);
}

.result{
    background:#1f3b1f;
    padding:25px;
    margin-top:20px;
    border-radius:20px;
}

.bar{
    width:100%;
    background:#333;
    height:25px;
    border-radius:20px;
    overflow:hidden;
}

.fill{
    height:100%;
    background:#4caf50;
    width:{{conf}}%;
}

a{
    color:#90ee90;
    font-size:18px;
    text-decoration:none;
}

</style>

</head>

<body>

<div class="container">

<h1>🐼 نتيجة التحليل</h1>

<img src="data:image/jpeg;base64,{{image}}">

<div class="result">

<h2>الحيوان المتوقع:</h2>

<h1>{{label}}</h1>

<h2>نسبة الثقة:</h2>

<div class="bar">
<div class="fill"></div>
</div>

<h2>{{conf}}%</h2>

</div>

<br>

<a href="/">العودة للرئيسية</a>

</div>

</body>
</html>
''',
label=prediction,
conf=round(confidence.item()*100,2),
image=img_base64)


if __name__ == "__main__":
    app.run(debug=True)