# Certificate Forgery Detection

Rebuilt from the code pasted in chat. Included: app.py, templates/index.html, scripts/ (load_data, preprocess, train_model, test_model, acc).

NOT included (you must add them): 
- dataset/train, dataset/test, dataset/valid (images + _annotations.csv)
- models/certificate_forgery_model.h5 (run scripts/train_model.py to create it)
- static/bg.jpeg (background image)

Setup:  pip install -r requirements.txt
Train:  python scripts/preprocess.py  then  python scripts/train_model.py  (run from the project root), move the .h5 into models/
Run:    python app.py
