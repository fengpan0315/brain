#include "brain.h"

#include <QApplication>
#include <QDataStream>
#include <QDir>
#include <QFile>
#include <QKeyEvent>
#include <QMessageBox>
#include <QOpenGLContext>
#include <QOpenGLFunctions>
#include <QOpenGLShader>
#include <QRegExp>
#include <QTextStream>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>

using namespace std;

// Rendering parameters copied from the original LAVA renderer
// (BrainActivationViewer / LAVA_glwidget.cpp and LAVA_Shader.*):
//   fragment = baseColor * NdotL * lightDiffuse + 0.25
static const float LAVA_NO_LIGHT[4] = {0.0f, 0.0f, 0.0f, 1.0f};
static const float LAVA_LIGHT_DIFFUSE[4] = {0.7f, 0.6f, 0.6f, 1.0f};
static const float LAVA_LIGHT_POSITION[4] = {20.0f, 10.0f, 0.0f,
                                             1.0f}; // eye space, positional
static const float LAVA_CONST_BRIGHTNESS[4] = {0.25f, 0.25f, 0.25f, 1.0f};
static const float LAVA_BASE_COLOR[4] = {1.0f, 1.0f, 1.0f,
                                         1.0f}; // colormap entry 0

// Electrode contacts: unlit red dots (unit spheres), as in DrawElectrodeSpheres
static const float ELECTRODE_RADIUS = 1.0f; // millimeters

// Default "[Activation Radius]" when the coordinate file does not carry one.
static const float DEFAULT_ACTIVATION_RADIUS = 8.0f; // millimeters

// Port of the original LAVA shaders (res/LAVA_Shader.vert/.frag). The vertex
// shader uploads one scalar per vertex (finalColorValue) and looks it up in a
// 1D colormap texture; the fragment shader reproduces
//   color * max(0, NdotL) * lightDiffuse + 0.25
// (the constant comes from the original's shininess==0 specular fallback).
// Normals are already flipped to face outward in loadCortex(), so unlike the
// original shader there is no in-shader negation here.
static const char *LAVA_VERTEX_SHADER =
    "#version 120\n"
    "attribute float finalColorValue;\n"
    "uniform sampler1D Tex1;\n"
    "varying vec3 vNormal;\n"
    "varying vec4 vPos;\n"
    "varying vec4 vColor;\n"
    "void main() {\n"
    "    vNormal = gl_NormalMatrix * gl_Normal;\n"
    "    vPos = gl_ModelViewMatrix * gl_Vertex;\n"
    "    vColor = texture1D(Tex1, finalColorValue);\n"
    "    gl_Position = ftransform();\n"
    "}\n";

static const char *LAVA_FRAGMENT_SHADER =
    "#version 120\n"
    "varying vec3 vNormal;\n"
    "varying vec4 vPos;\n"
    "varying vec4 vColor;\n"
    "void main() {\n"
    "    vec3 n = normalize(vNormal);\n"
    "    vec3 s = -normalize(vPos.xyz - gl_LightSource[0].position.xyz);\n"
    "    vec4 diffuse = vColor * max(0.0, dot(n, s)) * gl_LightSource[0].diffuse;\n"
    "    vec4 specular = vec4(0.25, 0.25, 0.25, 0.0);\n"
    "    gl_FragColor = diffuse + specular;\n"
    "}\n";

Viewer::Viewer(const QString &dataDir, QWidget *parent)
    : QGLViewer(parent), modelLoaded_(false), showElectrodes_(true),
      showActivations_(true), activationsLoaded_(false),
      activationRadius_(DEFAULT_ACTIVATION_RADIUS), nChannels_(0), nSamples_(0),
      samplingRate_(1), sampleIndex_(0), displayMin_(0.0f), displayMax_(1.0f),
      dataMin_(0.0f), dataMax_(1.0f), dataQ1_(0.0f), dataQ99_(1.0f),
      scaleMode_(0), conditionMode_(0), transcriptLoaded_(false),
      showStimMaps_(2), indexVBO_(QOpenGLBuffer::IndexBuffer),
      colorFront_(0), scalarDirty_(false), program_(NULL), colormapTex_(0),
      scalarLoc_(-1), sphereListBase_(0) {
  setWindowTitle("brain - cortex, electrodes and activations");

  QString errors;

  if (!loadCortex(dataDir + "/cortex.ctx"))
    errors += QString("Could not read cortex model from\n  %1/cortex.ctx\n")
                  .arg(dataDir);

  if (!loadElectrodes(dataDir + "/talairach_corrected.txt"))
    errors += QString("Could not read electrode coordinates from\n  "
                      "%1/talairach_corrected.txt\n")
                  .arg(dataDir);

  modelLoaded_ = !vertices_.empty();

  if (modelLoaded_) {
    computeSceneBoundingBox();
    printf("Loaded cortex: %u vertices, %u triangles, %u electrodes\n",
           static_cast<unsigned>(vertices_.size() / 3),
           static_cast<unsigned>(triangles_.size() / 3),
           static_cast<unsigned>(electrodes_.size()));

    // Activation overlay: colormap + time series, both optional.
    if (!loadColormap(dataDir + "/CM_jet_fadeMiddle.txt"))
      printf("No colormap found at %s/CM_jet_fadeMiddle.txt - activation "
             "rendering disabled\n",
             dataDir.toLocal8Bit().constData());
    else {
      QString activationError;
      if (!loadActivations(dataDir, &activationError)) {
        if (activationError.isEmpty())
          printf("No *_act.txt in %s - activation rendering disabled\n",
                 dataDir.toLocal8Bit().constData());
        else
          QMessageBox::warning(this, "brain example", activationError);
      }
    }

    if (activationsLoaded_) {
      buildVertexContributions();
      computeDisplayRanges();
      applyDisplayScale();
      setCurrentSample(0);

      if (loadTranscript(dataDir)) {
        computeConditionAverages();
        printf("Loaded transcript: %u conditions:",
               static_cast<unsigned>(conditionNames_.size()));
        for (unsigned int i = 0; i < conditionNames_.size(); ++i)
          printf(" \"%s\"(%u samples)", conditionNames_[i].toLocal8Bit().constData(),
                 conditionSampleCounts_[i]);
        printf("\n");
      }
    }

    if (loadStimMap(dataDir + "/stimMapping.csv"))
      printf("Loaded stimulation map: %u pairs\n",
             static_cast<unsigned>(stimPairs_.size()));
    fflush(stdout);
  } else {
    QMessageBox::warning(this, "brain example",
                         errors + "\nUsage: brain [dataDirectory]");
  }
}

void Viewer::init() {
  if (!modelLoaded_)
    return;

  const unsigned int vertexCount = vertices_.size() / 3;

  // --- Retained-mode geometry (uploaded once, as in LAVA_init) ---------
  vertexVBO_.create();
  vertexVBO_.setUsagePattern(QOpenGLBuffer::StaticDraw);
  vertexVBO_.bind();
  vertexVBO_.allocate(&vertices_[0], vertices_.size() * sizeof(float));

  normalVBO_.create();
  normalVBO_.setUsagePattern(QOpenGLBuffer::StaticDraw);
  normalVBO_.bind();
  normalVBO_.allocate(&normals_[0], normals_.size() * sizeof(float));

  indexVBO_.create();
  indexVBO_.setUsagePattern(QOpenGLBuffer::StaticDraw);
  indexVBO_.bind();
  indexVBO_.allocate(&triangles_[0], triangles_.size() * sizeof(unsigned int));

  for (int i = 0; i < 2; ++i) {
    colorVBO_[i].create();
    colorVBO_[i].setUsagePattern(QOpenGLBuffer::StreamDraw);
    colorVBO_[i].bind();
    colorVBO_[i].allocate(vertexCount * sizeof(float));
  }
  colorFront_ = 0;

  // --- Electrode spheres compiled once into display lists ---------------
  GLUquadric *quadric = gluNewQuadric();
  gluQuadricDrawStyle(quadric, GLU_FILL);
  gluQuadricNormals(quadric, GLU_SMOOTH);
  sphereListBase_ = glGenLists(static_cast<GLsizei>(electrodes_.size()));
  for (unsigned int i = 0; i < electrodes_.size(); ++i) {
    glNewList(sphereListBase_ + i, GL_COMPILE);
    gluSphere(quadric, ELECTRODE_RADIUS, 15, 10);
    glEndList();
  }
  gluDeleteQuadric(quadric);

  // --- LAVA shader + 1D colormap texture --------------------------------
  if (!colormap_.empty()) {
    program_ = new QOpenGLShaderProgram(this);
    if (!program_->addShaderFromSourceCode(QOpenGLShader::Vertex,
                                           LAVA_VERTEX_SHADER) ||
        !program_->addShaderFromSourceCode(QOpenGLShader::Fragment,
                                           LAVA_FRAGMENT_SHADER) ||
        !program_->link()) {
      fprintf(stderr, "brain: shader link failed:\n%s\n",
              program_->log().toLocal8Bit().constData());
      delete program_;
      program_ = NULL;
    } else {
      scalarLoc_ = program_->attributeLocation("finalColorValue");
      if (scalarLoc_ < 0) {
        fprintf(stderr, "brain: 'finalColorValue' attribute not found\n");
        delete program_;
        program_ = NULL;
      } else {
        program_->bind();
        program_->setUniformValue("Tex1", 0);
        program_->release();
      }
    }

    // 1D colormap texture on texture unit 0 (the sampler default).
    glGenTextures(1, &colormapTex_);
    glBindTexture(GL_TEXTURE_1D, colormapTex_);
    glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_1D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexImage1D(GL_TEXTURE_1D, 0, GL_RGBA,
                 static_cast<GLsizei>(colormap_.size() / 4), 0, GL_RGBA, GL_FLOAT,
                 &colormap_[0]);
  }

  if (activationsLoaded_) {
    // Play the activation time series in real time (the period matches the
    // sampling rate of the file, at least 30 ms per frame).
    setAnimationPeriod(max(30, static_cast<int>(1000 / samplingRate_)));
    startAnimation();
  }

  // Camera fit was computed from the data in computeSceneBoundingBox().
  restoreStateFromFile();
}

void Viewer::draw() {
  // The Qt5 port of QGLViewer renders its overlays with a QPainter, which can
  // leave GL_COLOR_MATERIAL enabled between frames. Reset the state so the
  // red glColor used for the electrodes never leaks into the brain material.
  glDisable(GL_COLOR_MATERIAL);
  glColor4f(1.0f, 1.0f, 1.0f, 1.0f);

  // Light fixed in eye space, exactly as the original renderer does
  // (glLightfv is issued with an identity modelview matrix).
  glMatrixMode(GL_MODELVIEW);
  glPushMatrix();
  glLoadIdentity();
  glLightfv(GL_LIGHT0, GL_POSITION, LAVA_LIGHT_POSITION);
  glPopMatrix();

  glLightfv(GL_LIGHT0, GL_AMBIENT, LAVA_NO_LIGHT);
  glLightfv(GL_LIGHT0, GL_DIFFUSE, LAVA_LIGHT_DIFFUSE);
  glLightfv(GL_LIGHT0, GL_SPECULAR, LAVA_NO_LIGHT);

  glLightModeli(GL_LIGHT_MODEL_TWO_SIDE, GL_FALSE);

  glEnable(GL_DEPTH_TEST);
  glEnable(GL_LIGHTING);
  glEnable(GL_LIGHT0);
  glEnable(GL_CULL_FACE);
  glFrontFace(GL_CCW);

  // --- Cortex surface -------------------------------------------------
  // Material for the fixed-pipeline fallback (activation overlay off). When
  // the overlay is on, the shader ignores it and computes
  //   color * max(0, NdotL) * lightDiffuse + 0.25
  // from gl_LightSource[0] itself; the constant term comes from the
  // shininess==0 specular fallback of the original fragment shader.
  glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT, LAVA_NO_LIGHT);
  glMaterialfv(GL_FRONT_AND_BACK, GL_DIFFUSE, LAVA_BASE_COLOR);
  glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, LAVA_NO_LIGHT);
  glMaterialfv(GL_FRONT_AND_BACK, GL_EMISSION, LAVA_CONST_BRIGHTNESS);

  // --- Activation overlay ----------------------------------------------
  // A per-vertex scalar (the weighted sum of the normalized electrode
  // activations) is uploaded as the shader attribute "finalColorValue" and
  // looked up in a 1D colormap texture, exactly as in the original
  // BrainActivationViewer (LAVA_Shader.vert/.frag). When the overlay is off
  // the cortex falls back to the fixed-pipeline base material.
  const bool colorize = showActivations_ && activationsLoaded_;
  if (colorize && program_) {
    if (scalarDirty_)
      uploadVertexScalars();
    program_->bind();
    // QPainter overlays may leave another texture unit active; pin unit 0
    // (the unit the "Tex1" sampler reads) before (re)binding the colormap.
    QOpenGLContext::currentContext()->functions()->glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_1D, colormapTex_);
    program_->enableAttributeArray(scalarLoc_);
    colorVBO_[colorFront_].bind();
    program_->setAttributeBuffer(scalarLoc_, GL_FLOAT, 0, 1, 0);
  }

  vertexVBO_.bind();
  glVertexPointer(3, GL_FLOAT, 0, 0);
  normalVBO_.bind();
  glNormalPointer(GL_FLOAT, 0, 0);
  indexVBO_.bind();

  glEnableClientState(GL_VERTEX_ARRAY);
  glEnableClientState(GL_NORMAL_ARRAY);
  glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(triangles_.size()),
                 GL_UNSIGNED_INT, 0);
  glDisableClientState(GL_NORMAL_ARRAY);
  glDisableClientState(GL_VERTEX_ARRAY);

  // Unbind the VBOs before any QPainter-based overlay runs (drawColorScale's
  // drawText). A still-bound element/array buffer makes QPainter's
  // glDrawElements treat its client index pointer as a VBO offset and crash
  // the driver; the original fixed-pipeline path never left a VBO bound.
  QOpenGLFunctions *gl = QOpenGLContext::currentContext()->functions();
  gl->glBindBuffer(GL_ARRAY_BUFFER, 0);
  gl->glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);

  if (colorize && program_) {
    program_->disableAttributeArray(scalarLoc_);
    program_->release();
    glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
  }

  // --- Electrode contacts ---------------------------------------------
  if (showElectrodes_ && !electrodes_.empty()) {
    // Unlit red dots, as in the original DrawElectrodeSpheres(). Each sphere
    // was compiled into a display list in init(), so only a glCallList is
    // issued here instead of re-tessellating with gluSphere every frame.
    glDisable(GL_LIGHTING);
    glColor4f(1.0f, 0.0f, 0.0f, 0.75f);

    for (unsigned int i = 0; i < electrodes_.size(); ++i) {
      glPushMatrix();
      glTranslatef(electrodes_[i].x, electrodes_[i].y, electrodes_[i].z);
      glCallList(sphereListBase_ + i);
      glPopMatrix();
    }

    glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
    glEnable(GL_LIGHTING);
  }

  // --- Stimulation map -------------------------------------------------
  if (showStimMaps_ != 0 && !stimPairs_.empty())
    drawStimMaps();

  if (colorize)
    drawColorScale();
}

void Viewer::animate() {
  if (!activationsLoaded_ || conditionMode_ != 0)
    return;
  setCurrentSample((sampleIndex_ + 1) % nSamples_);
}

void Viewer::keyPressEvent(QKeyEvent *e) {
  switch (e->key()) {
  case Qt::Key_E:
    showElectrodes_ = !showElectrodes_;
    update();
    break;
  case Qt::Key_A:
    showActivations_ = !showActivations_;
    update();
    break;
  case Qt::Key_P:
    if (activationsLoaded_) {
      if (animationIsStarted()) {
        stopAnimation();
        displayMessage(QString("paused at sample %1").arg(sampleIndex_));
      } else {
        startAnimation();
        displayMessage("playing");
      }
    }
    break;
  case Qt::Key_Comma:
    if (activationsLoaded_ && conditionMode_ == 0) {
      setCurrentSample((sampleIndex_ + nSamples_ - 1) % nSamples_);
      update();
    }
    break;
  case Qt::Key_Period:
    if (activationsLoaded_ && conditionMode_ == 0) {
      setCurrentSample((sampleIndex_ + 1) % nSamples_);
      update();
    }
    break;
  case Qt::Key_T:
    if (transcriptLoaded_) {
      conditionMode_ = (conditionMode_ + 1) % (conditionNames_.size() + 1);
      if (conditionMode_ == 0) {
        setCurrentSample(sampleIndex_);
        if (!animationIsStarted())
          startAnimation();
        displayMessage("live playback");
      } else {
        // QGLViewer::stopAnimation() does not reset its timer id, so calling it
        // when the animation is already stopped re-kills a stale id and warns
        // ("killTimer: timer id is not valid"). Only stop while it is running.
        if (animationIsStarted())
          stopAnimation();
        applyConditionAverage(conditionMode_ - 1);
        displayMessage(QString("%1: mean of %2 samples")
                           .arg(conditionNames_[conditionMode_ - 1])
                           .arg(conditionSampleCounts_[conditionMode_ - 1]));
      }
      update();
    }
    break;
  case Qt::Key_S:
    if (activationsLoaded_) {
      scaleMode_ = (scaleMode_ + 1) % 4;
      applyDisplayScale();
      update();
    }
    break;
  case Qt::Key_X:
    showStimMaps_ = (showStimMaps_ + 1) % 3;
    displayMessage(showStimMaps_ == 0   ? QString("stim maps off")
                   : showStimMaps_ == 1 ? QString("stim maps: conditions only")
                                        : QString("stim maps: all"));
    update();
    break;
  default:
    QGLViewer::keyPressEvent(e);
  }
}

QString Viewer::helpString() const {
  QString text("<h2>brain</h2>");
  text += "Displays a brain cortex surface with electrode contact positions "
          "(Talairach millimeters).";
  if (activationsLoaded_)
    text += " The per-electrode activation time series is projected onto the "
            "cortex within the activation radius of each contact.<br><br>";
  else
    text += "<br><br>";
  text += "<b>e</b> toggles the electrode display.<br>";
  text += "<b>a</b> toggles the activation overlay.<br>";
  text += "<b>p</b> plays/pauses the activation time series.<br>";
  text += "<b>,</b> and <b>.</b> step one sample backward/forward.<br>";
  text += "<b>s</b> cycles the display scale "
          "(0-1 / -25..15 / full range / 1-99 percentile).<br>";
  text += "<b>x</b> cycles the stimulation map display "
          "(all / conditions only / off).<br>";
  if (transcriptLoaded_)
    text += "<b>t</b> cycles live playback and the per-condition mean "
            "activation (conditions from the transcript, silence last)."
            "<br><br>";
  text += QGLViewer::helpString();
  return text;
}

bool Viewer::loadCortex(const QString &fileName) {
  QFile file(fileName);
  if (!file.open(QIODevice::ReadOnly))
    return false;

  char header[64];
  qint64 read = file.readLine(header, sizeof(header));
  if (read <= 0 || QString(header).trimmed() != "BrainActivationViewer Cortex")
    return false;

  QDataStream in(&file);

  unsigned int vertexCount = 0, triangleCount = 0, normalCount = 0;
  if (in.readRawData((char *)&vertexCount, 4) != 4 ||
      in.readRawData((char *)&triangleCount, 4) != 4 ||
      in.readRawData((char *)&normalCount, 4) != 4)
    return false;

  if (vertexCount == 0 || triangleCount == 0 || normalCount != vertexCount)
    return false;

  vertices_.resize(3 * vertexCount);
  triangles_.resize(3 * triangleCount);
  normals_.resize(3 * normalCount);

  if (in.readRawData((char *)&vertices_[0],
                     vertices_.size() * sizeof(float)) !=
      (qint64)(vertices_.size() * sizeof(float)))
    return false;
  if (in.readRawData((char *)&triangles_[0],
                     triangles_.size() * sizeof(unsigned int)) !=
      (qint64)(triangles_.size() * sizeof(unsigned int)))
    return false;
  if (in.readRawData((char *)&normals_[0],
                     normals_.size() * sizeof(float)) !=
      (qint64)(normals_.size() * sizeof(float)))
    return false;

  // The original vertex shader uses negated normals (normal *= -1.0):
  // the normals stored in the file point inwards.
  for (unsigned int i = 0; i < normals_.size(); ++i)
    normals_[i] = -normals_[i];

  return true;
}

bool Viewer::loadElectrodes(const QString &fileName) {
  QFile file(fileName);
  if (!file.open(QIODevice::ReadOnly | QIODevice::Text))
    return false;

  QTextStream stream(&file);
  QString section;

  while (!stream.atEnd()) {
    const QString line = stream.readLine().trimmed();
    if (line.isEmpty())
      continue;

    if (line.startsWith('[') && line.endsWith(']')) {
      section = line;
      continue;
    }

    if (section == "[Activation Radius]") {
      bool ok = false;
      const float radius = line.toFloat(&ok);
      if (ok && radius > 0.0f)
        activationRadius_ = radius;
    } else if (section == "[Electrode Coordinates]") {
      const QStringList tokens =
          line.split(QRegExp("\\s+"), QString::SkipEmptyParts);
      if (tokens.size() >= 3)
        electrodes_.push_back(qglviewer::Vec(tokens[0].toFloat(),
                                             tokens[1].toFloat(),
                                             tokens[2].toFloat()));
    }
  }

  return !electrodes_.empty();
}

bool Viewer::loadColormap(const QString &fileName) {
  QFile file(fileName);
  if (!file.open(QIODevice::ReadOnly | QIODevice::Text))
    return false;

  QTextStream stream(&file);
  for (;;) {
    float component;
    stream >> component;
    if (stream.status() != QTextStream::Ok)
      break;
    colormap_.push_back(component);
  }

  // Entries of 4 components each (r g b a), at least a first and last entry.
  if (colormap_.empty() || colormap_.size() % 4 != 0 ||
      colormap_.size() / 4 < 2) {
    colormap_.clear();
    return false;
  }
  return true;
}

bool Viewer::loadActivations(const QString &dataDir, QString *error) {
  const QStringList candidates =
      QDir(dataDir).entryList(QStringList() << "*_act.txt", QDir::Files,
                              QDir::Name);
  if (candidates.isEmpty())
    return false; // no file: benign, activation rendering stays off

  const QString fileName = QDir(dataDir).filePath(candidates.first());
  QFile file(fileName);
  if (!file.open(QIODevice::ReadOnly | QIODevice::Text)) {
    *error = QString("Could not read activation data from\n  %1").arg(fileName);
    return false;
  }

  QTextStream stream(&file);

  qint64 channels = 0, samples = 0;
  stream >> channels >> samples >> samplingRate_;
  if (stream.status() != QTextStream::Ok || channels <= 0 || samples <= 0 ||
      samplingRate_ == 0) {
    *error = QString("Invalid header in activation file\n  %1\n"
                     "Expected: nChannels nSamples samplingRate")
                 .arg(fileName);
    return false;
  }

  if (static_cast<unsigned int>(channels) > electrodes_.size()) {
    *error = QString("Activation file lists %1 channels, but only %2 electrode "
                     "contacts are defined in the talairach file:\n  %3")
                 .arg(static_cast<int>(channels))
                 .arg(electrodes_.size())
                 .arg(fileName);
    return false;
  }
  // The file may contain fewer channels than there are electrodes
  // (task-specific submontages): channel i maps to electrode i positionally,
  // contacts without a recorded channel render as "no data".

  nChannels_ = static_cast<unsigned int>(channels);
  nSamples_ = static_cast<unsigned int>(samples);
  activationData_.resize(nChannels_ * nSamples_);

  unsigned int count = 0;
  while (count < activationData_.size()) {
    stream >> activationData_[count];
    if (stream.status() != QTextStream::Ok)
      break;
    ++count;
  }

  if (count < activationData_.size()) {
    *error = QString("Activation file truncated: expected %1 values, read "
                     "%2:\n  %3")
                 .arg(activationData_.size())
                 .arg(count)
                 .arg(fileName);
    activationData_.clear();
    nChannels_ = nSamples_ = 0;
    return false;
  }

  activationsLoaded_ = true;
  printf("Loaded activations: %u recorded channels of %u electrodes, %u "
         "samples at %u Hz (radius %.1f mm)\n",
         nChannels_, static_cast<unsigned>(electrodes_.size()), nSamples_,
         samplingRate_, activationRadius_);
  return true;
}

bool Viewer::loadStimMap(const QString &fileName) {
  // Port of LoadStimMap(): "E1,E2,Result,Side" rows after a format header.
  QFile file(fileName);
  if (!file.open(QIODevice::ReadOnly | QIODevice::Text))
    return false;

  QTextStream stream(&file);

  const QStringList header = stream.readLine().split(',');
  if (header.size() < 3 || header[0].toLower() != "e1" ||
      header[1].toLower() != "e2" || header[2].toLower() != "result")
    return false;

  while (!stream.atEnd()) {
    const QStringList tokens = stream.readLine().split(',');
    if (tokens.size() < 2)
      continue;

    bool ok1 = false, ok2 = false;
    const int e1 = tokens[0].toInt(&ok1);
    const int e2 = tokens[1].toInt(&ok2);
    if (!ok1 || !ok2)
      continue;
    if (e1 < 1 || e2 < 1 ||
        (unsigned int)e1 > electrodes_.size() ||
        (unsigned int)e2 > electrodes_.size())
      continue; // original indexes the array unguarded; skip instead

    StimPair pair;
    pair.e1 = (unsigned int)e1;
    pair.e2 = (unsigned int)e2;
    pair.condition = tokens.size() > 2 ? tokens[2] : QString("");
    stimPairs_.push_back(pair);
  }

  return !stimPairs_.empty();
}

void Viewer::drawStimMaps() {
  // Port of DrawStimMaps(): thick unlit lines between stimulated electrode
  // pairs, pushed 2% outward from the origin to clear the surface. Colors
  // as in the original map: aphasia = yellow, face = green, arm = blue,
  // everything else (including "none") = black.
  glDisable(GL_LIGHTING);

  glLineWidth(4.0f);
  glBegin(GL_LINES);
  for (unsigned int i = 0; i < stimPairs_.size(); ++i) {
    const QString &condition = stimPairs_[i].condition;
    if (showStimMaps_ == 1 &&
        (condition.isEmpty() || condition == "none"))
      continue;

    if (condition == "aphasia")
      glColor3f(1.0f, 1.0f, 0.0f);
    else if (condition == "face")
      glColor3f(0.0f, 1.0f, 0.0f);
    else if (condition == "arm")
      glColor3f(0.0f, 0.0f, 1.0f);
    else
      glColor3f(0.0f, 0.0f, 0.0f);

    const qglviewer::Vec &p1 = electrodes_[stimPairs_[i].e1 - 1];
    const qglviewer::Vec &p2 = electrodes_[stimPairs_[i].e2 - 1];
    glVertex3f(1.02f * p1.x, 1.02f * p1.y, 1.02f * p1.z);
    glVertex3f(1.02f * p2.x, 1.02f * p2.y, 1.02f * p2.z);
  }
  glEnd();
  glLineWidth(1.0f);

  glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
  glEnable(GL_LIGHTING);
}

void Viewer::buildVertexContributions() {
  // Port of LAVA_CalcPoints()/CalcPoint(): every vertex closer than
  // activationRadius_ to an electrode collects that electrode with a linear
  // distance falloff of 1 - distance/radius.
  const unsigned int vertexCount = static_cast<unsigned>(vertices_.size() / 3);
  const float radius = activationRadius_;
  const float radius2 = radius * radius;

  vector<vector<pair<unsigned int, float> > > perVertex(vertexCount);
  for (unsigned int e = 0; e < electrodes_.size(); ++e) {
    const float ex = electrodes_[e].x;
    const float ey = electrodes_[e].y;
    const float ez = electrodes_[e].z;

    for (unsigned int v = 0; v < vertexCount; ++v) {
      const float dx = vertices_[3 * v] - ex;
      const float dy = vertices_[3 * v + 1] - ey;
      const float dz = vertices_[3 * v + 2] - ez;
      const float d2 = dx * dx + dy * dy + dz * dz;

      if (d2 <= radius2)
        perVertex[v].push_back(
            make_pair(e, 1.0f - sqrtf(d2) / radius));
    }
  }

  // Flatten the per-vertex lists into a contiguous index + entries layout.
  vertexContributionBegin_.assign(vertexCount + 1, 0);
  size_t total = 0;
  for (unsigned int v = 0; v < vertexCount; ++v) {
    vertexContributionBegin_[v] = static_cast<unsigned int>(total);
    total += perVertex[v].size();
  }
  vertexContributionBegin_[vertexCount] = static_cast<unsigned int>(total);

  vertexContributions_.resize(total);
  for (unsigned int v = 0; v < vertexCount; ++v)
    copy(perVertex[v].begin(), perVertex[v].end(),
         vertexContributions_.begin() + vertexContributionBegin_[v]);
}

void Viewer::computeDisplayRanges() {
  // Statistics over every value in the file, exactly like the original's
  // mSortedValues (the "no data" markers of the export are included).
  if (activationData_.empty())
    return;

  vector<float> sorted(activationData_);
  sort(sorted.begin(), sorted.end());
  const size_t n = sorted.size();

  dataMin_ = sorted.front();
  dataMax_ = sorted.back();
  dataQ1_ = sorted[(size_t)(0.01f * (n - 1))];
  dataQ99_ = sorted[(size_t)(0.99f * (n - 1))];

  printf("Activation data: min %.2f, max %.2f, q1 %.2f, q99 %.2f\n",
         dataMin_, dataMax_, dataQ1_, dataQ99_);
}

void Viewer::applyDisplayScale() {
  // The four autoscale choices of the original Display configuration
  // ("0 - 1" is the startup default and leaves most supra-threshold
  // channels saturated at the top of the colormap).
  switch (scaleMode_) {
  case 1:
    displayMin_ = -25.0f;
    displayMax_ = 15.0f;
    break;
  case 2:
    displayMin_ = dataMin_;
    displayMax_ = dataMax_;
    break;
  case 3:
    displayMin_ = dataQ1_;
    displayMax_ = dataQ99_;
    break;
  case 0:
  default:
    displayMin_ = 0.0f;
    displayMax_ = 1.0f;
    break;
  }

  if (displayMax_ < displayMin_) {
    const float tmp = displayMin_;
    displayMin_ = displayMax_;
    displayMax_ = tmp;
  }
  if (displayMax_ == displayMin_)
    displayMax_ = displayMin_ + 1.0f;

  printf("Activation display scale %d: [%.2f, %.2f]\n", scaleMode_,
         displayMin_, displayMax_);
  if (activationsLoaded_ && !vertexScalars_.empty())
    refreshActivationDisplay(); // recompute colors with the new scale
}

void Viewer::setCurrentSample(unsigned int sample) {
  if (!activationsLoaded_ || nSamples_ == 0)
    return;

  sampleIndex_ = sample % nSamples_;
  electrodeValues_.assign(
      activationData_.begin() + sampleIndex_ * nChannels_,
      activationData_.begin() + (sampleIndex_ + 1) * nChannels_);

  updateVertexColors();
}

void Viewer::updateVertexColors() {
  // Port of LAVA_ComputeFinalColor(): every vertex accumulates the normalized
  // activation of its contributing electrodes, weighted by the distance
  // falloff. The raw scalar is stored per vertex; the colormap lookup now
  // happens in the fragment shader via a clamped 1D texture, so no clamping
  // or interpolation is done here.
  const unsigned int vertexCount = static_cast<unsigned>(vertices_.size() / 3);
  vertexScalars_.assign(vertexCount, 0.0f);

  const float range = displayMax_ - displayMin_;
  for (unsigned int v = 0; v < vertexCount; ++v) {
    const unsigned int begin = vertexContributionBegin_[v];
    const unsigned int end = vertexContributionBegin_[v + 1];
    if (begin == end)
      continue; // out of every electrode radius: scalar 0 -> base color

    float scalar = 0.0f;
    for (unsigned int k = begin; k < end; ++k) {
      const unsigned int electrode = vertexContributions_[k].first;
      // Contacts without a recorded channel stay at 0, like the original's
      // zero-filled plot buffer; "no data" markers are regular values and
      // simply saturate at the top of the colormap.
      const float value =
          electrode < electrodeValues_.size() ? electrodeValues_[electrode]
                                              : 0.0f;
      scalar += ((value - displayMin_) / range) * vertexContributions_[k].second;
    }
    vertexScalars_[v] = scalar;
  }

  scalarDirty_ = true;
}

void Viewer::uploadVertexScalars() {
  if (vertexScalars_.empty())
    return;

  // Double-buffered color VBO: write to the buffer the GPU is not reading and
  // flip, mirroring the original's ping-pong ColorVBOID/ColorVBOID2.
  const int back = 1 - colorFront_;
  colorVBO_[back].bind();
  void *p = colorVBO_[back].map(QOpenGLBuffer::WriteOnly);
  if (p) {
    memcpy(p, &vertexScalars_[0], vertexScalars_.size() * sizeof(float));
    colorVBO_[back].unmap();
  }
  colorFront_ = back;
  scalarDirty_ = false;
}

void Viewer::refreshActivationDisplay() {
  if (conditionMode_ == 0)
    setCurrentSample(sampleIndex_);
  else
    applyConditionAverage(conditionMode_ - 1);
}

bool Viewer::loadTranscript(const QString &dataDir) {
  // Port of Transcript::ReadFile(): keep "Dialogue:" events (start, end,
  // condition name); everything else in the .ass file is skipped.
  const QStringList candidates =
      QDir(dataDir).entryList(QStringList() << "*_transcript.ass", QDir::Files,
                              QDir::Name);
  if (candidates.isEmpty())
    return false;

  QFile file(QDir(dataDir).filePath(candidates.first()));
  if (!file.open(QIODevice::ReadOnly | QIODevice::Text))
    return false;

  std::map<QString, unsigned int> conditionIndex;

  QTextStream stream(&file);
  while (!stream.atEnd()) {
    QString line = stream.readLine();
    if (!line.startsWith("Dialogue:"))
      continue;
    line.remove("Dialogue: ");

    const QStringList tokens = line.split(",");
    if (tokens.size() < 9)
      continue;

    // times "h:mm:ss.cc" -> milliseconds
    double startMs = 0.0, endMs = 0.0;
    bool ok = true;
    for (int t = 0; t < 2 && ok; ++t) {
      const QStringList parts = tokens[1 + t].split(":");
      if (parts.size() != 3) {
        ok = false;
        break;
      }
      const double ms = ((parts[0].toInt() * 60 + parts[1].toInt()) * 60.0 +
                         parts[2].toDouble()) * 1000.0;
      if (t == 0)
        startMs = ms;
      else
        endMs = ms;
    }
    if (!ok || endMs < startMs)
      continue;

    const QString condition = tokens[4].trimmed();
    if (condition.isEmpty())
      continue;

    // TranscriptLine::GetSamples(): floor(start*fs) .. ceil(end*fs)
    const double fs = samplingRate_;
    int s1 = (int)std::floor(startMs * fs / 1000.0);
    int s2 = (int)std::ceil(endMs * fs / 1000.0);
    if (s2 < 0 || s1 >= (int)nSamples_)
      continue;
    s1 = std::max(0, s1);
    s2 = std::min((int)nSamples_ - 1, s2);

    if (!conditionIndex.count(condition)) {
      conditionIndex[condition] = conditionNames_.size();
      conditionNames_.push_back(condition);
    }

    TranscriptEvent event;
    event.firstSample = (unsigned int)s1;
    event.lastSample = (unsigned int)s2;
    event.condition = conditionIndex[condition];
    transcriptEvents_.push_back(event);
  }

  transcriptLoaded_ = !transcriptEvents_.empty();
  return transcriptLoaded_;
}

void Viewer::computeConditionAverages() {
  // Mean activation per channel over the samples of each condition's
  // events; the last entry is the "(silence)" complement, as in the
  // original's appended transcript row.
  const unsigned int conditionCount = conditionNames_.size() + 1;
  conditionAverages_.assign(conditionCount,
                            std::vector<float>(nChannels_, 0.0f));
  conditionSampleCounts_.assign(conditionCount, 0);

  std::vector<double> sums(conditionCount * nChannels_, 0.0);

  for (unsigned int i = 0; i < transcriptEvents_.size(); ++i) {
    const TranscriptEvent &event = transcriptEvents_[i];
    double *sum = &sums[event.condition * nChannels_];
    for (unsigned int s = event.firstSample; s <= event.lastSample; ++s)
      for (unsigned int c = 0; c < nChannels_; ++c)
        sum[c] += activationData_[s * nChannels_ + c];
    const unsigned int n = event.lastSample - event.firstSample + 1;
    conditionSampleCounts_[event.condition] += n;
  }

  // silence: every sample before the last event that no event covers
  std::vector<bool> active(nSamples_, false);
  unsigned int maxSample = 0;
  for (unsigned int i = 0; i < transcriptEvents_.size(); ++i) {
    for (unsigned int s = transcriptEvents_[i].firstSample;
         s <= transcriptEvents_[i].lastSample; ++s)
      active[s] = true;
    maxSample = std::max(maxSample, transcriptEvents_[i].lastSample);
  }
  const unsigned int silence = conditionNames_.size();
  double *sum = &sums[silence * nChannels_];
  for (unsigned int s = 0; s < maxSample; ++s)
    if (!active[s]) {
      for (unsigned int c = 0; c < nChannels_; ++c)
        sum[c] += activationData_[s * nChannels_ + c];
      ++conditionSampleCounts_[silence];
    }

  conditionNames_.push_back("(silence)");

  for (unsigned int k = 0; k < conditionCount; ++k) {
    if (conditionSampleCounts_[k] == 0)
      continue;
    for (unsigned int c = 0; c < nChannels_; ++c)
      conditionAverages_[k][c] =
          sums[k * nChannels_ + c] / conditionSampleCounts_[k];
  }
}

void Viewer::applyConditionAverage(unsigned int condition) {
  if (condition >= conditionAverages_.size())
    return;

  electrodeValues_ = conditionAverages_[condition];
  updateVertexColors();
}

void Viewer::colormapColor(float t, float rgb[3]) const {
  // Linear interpolation between colormap entries, clamped at both ends:
  // the software equivalent of the original 1D texture in GL_LINEAR /
  // GL_CLAMP_TO_EDGE mode.
  const unsigned int entries = static_cast<unsigned>(colormap_.size() / 4);
  if (entries == 0) {
    rgb[0] = rgb[1] = rgb[2] = 1.0f;
    return;
  }

  t = max(0.0f, min(1.0f, t));
  const float f = t * (entries - 1);
  const unsigned int i0 = static_cast<unsigned int>(f);
  const unsigned int i1 = min(i0 + 1, entries - 1);
  const float a = f - static_cast<float>(i0);

  for (int c = 0; c < 3; ++c)
    rgb[c] = (1.0f - a) * colormap_[4 * i0 + c] + a * colormap_[4 * i1 + c];
}

void Viewer::drawColorScale() {
  // Colorbar in the bottom-left corner, labeled with the current display
  // range, mirroring the original DrawScale() overlay.
  const float x0 = 20.0f, y0 = 20.0f, w = 12.0f, h = 100.0f;

  glDisable(GL_LIGHTING);
  glDisable(GL_DEPTH_TEST);

  startScreenCoordinatesSystem(true); // origin bottom-left, y up
  glBegin(GL_QUADS);
  for (int i = 0; i < (int)h; ++i) {
    float rgb[3];
    colormapColor(i / (h - 1.0f), rgb);
    glColor3fv(rgb);
    const float y = y0 + i;
    glVertex2f(x0, y);
    glVertex2f(x0 + w, y);
    glVertex2f(x0 + w, y + 1.0f);
    glVertex2f(x0, y + 1.0f);
  }
  glEnd();

  glColor3f(0.2f, 0.2f, 0.2f);
  glBegin(GL_LINE_LOOP);
  glVertex2f(x0 - 0.5f, y0 - 0.5f);
  glVertex2f(x0 + w + 0.5f, y0 - 0.5f);
  glVertex2f(x0 + w + 0.5f, y0 + h + 0.5f);
  glVertex2f(x0 - 0.5f, y0 + h + 0.5f);
  glEnd();
  stopScreenCoordinatesSystem();

  glEnable(GL_DEPTH_TEST);
  glEnable(GL_LIGHTING);

  // drawText uses Qt coordinates (origin top-left, y down) and the current
  // GL color for the glyphs.
  glColor3f(1.0f, 1.0f, 1.0f);
  drawText((int)(x0 + w) + 8, height() - (int)(y0 + h) + 14,
           QString::number(displayMax_, 'f', 1));
  drawText((int)(x0 + w) + 8, height() - (int)y0 + 4,
           QString::number(displayMin_, 'f', 1));
  glColor4f(1.0f, 1.0f, 1.0f, 1.0f);
}

void Viewer::computeSceneBoundingBox() {
  qglviewer::Vec minV(1e9f, 1e9f, 1e9f), maxV(-1e9f, -1e9f, -1e9f);

  const unsigned int vertexCount = vertices_.size() / 3;
  for (unsigned int i = 0; i < vertexCount; ++i)
    for (unsigned int c = 0; c < 3; ++c) {
      const float v = vertices_[3 * i + c];
      if (v < minV[c])
        minV[c] = v;
      if (v > maxV[c])
        maxV[c] = v;
    }

  for (unsigned int i = 0; i < electrodes_.size(); ++i)
    for (unsigned int c = 0; c < 3; ++c) {
      const float v = electrodes_[i][c];
      if (v < minV[c])
        minV[c] = v;
      if (v > maxV[c])
        maxV[c] = v;
    }

  const qglviewer::Vec center = 0.5f * (minV + maxV);
  qreal radius = 0.0;

  for (unsigned int i = 0; i < vertexCount; ++i) {
    const qglviewer::Vec v(vertices_[3 * i], vertices_[3 * i + 1],
                           vertices_[3 * i + 2]);
    radius = max(radius, (v - center).norm());
  }
  for (unsigned int i = 0; i < electrodes_.size(); ++i)
    radius = max(radius, (electrodes_[i] - center).norm());

  setSceneCenter(center);
  setSceneRadius(radius);
  camera()->showEntireScene();
}
