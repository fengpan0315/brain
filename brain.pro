# brain - cortex and electrode rendering example, standalone version.
#
# Links against the pre-built QGLViewer library located in ./QGLViewer
# (libQGLViewer2.a / libQGLViewerd2.a and the matching DLLs).
#
# Data files are expected in ./assets (cortex.ctx, talairach_corrected.txt).
# Usage: brain [dataDirectory]

QT          += core gui widgets xml opengl
TEMPLATE     = app
TARGET       = brain
CONFIG      += console no_keywords
CONFIG      -= app_bundle

INCLUDEPATH += $$PWD

HEADERS      = brain.h
SOURCES      = brain.cpp main.cpp

win32 {
  LIBS += -lopengl32 -lglu32

  CONFIG(debug, debug|release) {
    LIBS += -L$$PWD/QGLViewer -lQGLViewerd2
  } else {
    LIBS += -L$$PWD/QGLViewer -lQGLViewer2
  }
}
