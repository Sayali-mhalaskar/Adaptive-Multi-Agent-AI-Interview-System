# Face model files

Already included (face-api.js 0.22.2 + its official TinyFaceDetector and FaceExpressionNet weights,
from https://github.com/justadudewhohacks/face-api.js, MIT licence, see FACE-API-LICENSE.txt):

    app/static/face/face-api.min.js
    app/static/face/models/tiny_face_detector_model-*   (face finder)
    app/static/face/models/face_expression_model-*      (7 expressions)

Using a different model? Register an adapter in `app/static/js/face_expression.js`
(see the comment at the top of that file) that returns, per video frame,
`{ expressions: { neutral, happy, sad, angry, fearful, disgusted, surprised } }`
or `null` when no face is visible.

If the files are missing, the camera card still shows your video and confidence uses your wording only.
