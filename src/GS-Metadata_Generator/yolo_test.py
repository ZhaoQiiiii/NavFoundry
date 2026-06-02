from ultralytics import YOLOE


model = YOLOE("yoloe-26n-seg-pf.pt")
# model = YOLOE("yoloe-26s-seg-pf.pt")
# model = YOLOE("yoloe-26m-seg-pf.pt")
# model = YOLOE("yoloe-26l-seg-pf.pt")
# model = YOLOE("yoloe-26x-seg-pf.pt")

results = model.predict(source="DSCF4740.JPG", conf=0.5, save=True)

for r in results:
    r.show()