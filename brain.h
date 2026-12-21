#include <QGLViewer/qglviewer.h>

#include <QOpenGLBuffer>
#include <QOpenGLShaderProgram>
#include <QString>
#include <utility>
#include <vector>

// Displays a brain cortex surface (triangular mesh stored in a binary
// "BrainActivationViewer Cortex" file) together with the electrode contact
// positions listed in a talairach coordinate file. Coordinates are expressed
// in Talairach millimeters.
//
// If the data directory also contains an activation time series (*_act.txt,
// one row of per-electrode values per time step) and a colormap
// (CM_jet_fadeMiddle.txt), the activation of the current time step is
// projected onto the cortex, as in the original BrainActivationViewer:
// each vertex within the "[Activation Radius]" of an electrode accumulates
//   ((value_e - displayMin) / displayRange)) * (1 - distance/radius)
// and the summed scalar is mapped through the colormap.
class Viewer : public QGLViewer {
  Q_OBJECT

protected:
  virtual void init();
  virtual void draw();
  virtual void animate();
  virtual QString helpString() const;
  virtual void keyPressEvent(QKeyEvent *e);

public:
  Viewer(const QString &dataDir, QWidget *parent = 0);

  bool modelLoaded() const { return modelLoaded_; }

private:
  // cortex.ctx: header line, 3 uint32 counts, then vertices (3 x nv floats),
  // triangle indices (3 x nt uint32) and vertex normals (3 x nn floats).
  bool loadCortex(const QString &fileName);
  // talairach_corrected.txt: "[Activation Radius]" (millimeters) and
  // "[Electrode Coordinates]" sections, one "x y z" line per contact.
  bool loadElectrodes(const QString &fileName);
  // CM_jet_fadeMiddle.txt: one "r g b a" line per colormap entry.
  bool loadColormap(const QString &fileName);
  // First *_act.txt in dataDir: nChannels nSamples samplingRate, then
  // nSamples rows of nChannels values.
  bool loadActivations(const QString &dataDir, QString *error);
  // stimMapping.csv: "E1,E2,Result,Side" rows, 1-based electrode pair and
  // stimulation result ("none", "aphasia", "face", "arm", ...).
  bool loadStimMap(const QString &fileName);
  // Port of DrawStimMaps(): thick lines between stimulated pairs.
  void drawStimMaps();
  // First *_transcript.ass in dataDir: Aegisub "Dialogue:" events with a
  // start/end time and a condition name (the Name field).
  bool loadTranscript(const QString &dataDir);
  // Per-condition mean activation over the samples covered by its events,
  // plus the "(silence)" complement (port of GetSilentSamples).
  void computeConditionAverages();
  // Shows the averaged activation of one condition instead of a live sample.
  void applyConditionAverage(unsigned int condition);
  // Recomputes the displayed colors for the current mode (live / averaged).
  void refreshActivationDisplay();

  // Precomputes, for every cortex vertex, the (electrode, weight) pairs of
  // all electrodes within activationRadius_ (weight = 1 - distance/radius).
  void buildVertexContributions();
  // Statistics over the raw activation values (all values included, as in
  // the original mSortedValues): min/max and 1st/99th percentile.
  void computeDisplayRanges();
  // Applies the scale mode (0..3) as displayMin_/displayMax_ and refreshes
  // the vertex colors. Modes mirror the original autoscale choices:
  // 0: [0,1] (default), 1: [-25,15], 2: full range, 3: 1..99 percentile.
  void applyDisplayScale();
  // Copies row "sample" into electrodeValues_ and refreshes vertexScalars_.
  void setCurrentSample(unsigned int sample);
  // Recomputes the per-vertex activation scalars from the current
  // electrodeValues_ and scale; they are uploaded to the color VBO on the
  // next draw (see uploadVertexScalars()).
  void updateVertexColors();
  // Uploads vertexScalars_ into the idle color VBO and flips the front buffer,
  // mirroring the original's double-buffered ColorVBOID/ColorVBOID2.
  void uploadVertexScalars();
  // t in [0,1] -> colormap color, linearly interpolated as with a filtered
  // 1D texture clamped to the edge (GL_LINEAR / GL_CLAMP_TO_EDGE).
  void colormapColor(float t, float rgb[3]) const;

  void computeSceneBoundingBox();
  void drawColorScale();

  bool modelLoaded_;
  bool showElectrodes_;

  std::vector<float> vertices_;          // 3 floats per vertex
  std::vector<unsigned int> triangles_;  // 3 indices per triangle
  std::vector<float> normals_;           // 3 floats per vertex
  std::vector<qglviewer::Vec> electrodes_;

  // --- activation rendering -------------------------------------------
  bool showActivations_;    // 'a' toggles
  bool activationsLoaded_;  // *_act.txt found and parsed
  float activationRadius_;  // from "[Activation Radius]", millimeters

  std::vector<float> colormap_;       // 4 floats (rgba) per entry
  std::vector<float> activationData_; // nSamples_ rows of nChannels_ values
  unsigned int nChannels_;
  unsigned int nSamples_;
  unsigned int samplingRate_;
  unsigned int sampleIndex_;

  std::vector<float> electrodeValues_; // current time step, one per contact
  float displayMin_, displayMax_;      // active colormap mapping range
  float dataMin_, dataMax_;            // full range of the loaded data
  float dataQ1_, dataQ99_;             // 1st/99th percentile of the data
  int scaleMode_;

  // vertex -> contributing electrodes, CSR layout:
  // contributions of vertex v live in vertexContributions_ between
  // vertexContributionBegin_[v] and vertexContributionBegin_[v + 1].
  std::vector<unsigned int> vertexContributionBegin_;
  std::vector<std::pair<unsigned int, float> > vertexContributions_;

  std::vector<float> vertexScalars_; // 1 float per vertex (colormap scalar)

  // --- transcript condition averaging ---------------------------------
  struct TranscriptEvent {
    unsigned int firstSample, lastSample; // inclusive, clipped to the data
    unsigned int condition;               // index into conditionNames_
  };
  std::vector<TranscriptEvent> transcriptEvents_;
  std::vector<QString> conditionNames_; // "(silence)" appended last
  std::vector<std::vector<float> > conditionAverages_;
  std::vector<unsigned int> conditionSampleCounts_;
  int conditionMode_; // 0 = live playback, i > 0 = condition i-1 average
  bool transcriptLoaded_;

  // --- stimulation mapping --------------------------------------------
  struct StimPair {
    unsigned int e1, e2; // 1-based contact numbers, as in the file
    QString condition;
  };
  std::vector<StimPair> stimPairs_;
  int showStimMaps_; // 0 = off, 1 = conditions only, 2 = all (default)

  // --- retained-mode rendering state ----------------------------------
  QOpenGLBuffer vertexVBO_, normalVBO_; // GL_STATIC_DRAW geometry
  QOpenGLBuffer indexVBO_;              // GL_STATIC_DRAW triangle indices
  QOpenGLBuffer colorVBO_[2];           // GL_STREAM_DRAW, double buffered
  int colorFront_; // colorVBO_ index currently holding the data the GPU reads
  bool scalarDirty_; // vertexScalars_ changed and still needs an upload
  QOpenGLShaderProgram *program_; // LAVA_Shader port (NULL if no colormap)
  GLuint colormapTex_;            // 1D colormap texture
  int scalarLoc_;                 // "finalColorValue" attribute location
  GLuint sphereListBase_;         // display list base for electrode spheres
};
