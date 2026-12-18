#include <QApplication>
#include <QCoreApplication>
#include <QDir>
#include <QFile>
#include <QStringList>

#include "brain.h"

// The data files (cortex.ctx, talairach_corrected.txt) are located in the
// "assets" folder of the project. May be overridden on the command line:
//   brain [dataDirectory]
static QString findDataDir(const QStringList &arguments) {
  if (arguments.size() > 1)
    return QDir::toNativeSeparators(arguments.at(1));

  // Walk up from the executable directory so that in-source builds,
  // debug/release subdirectories and shadow build trees all find the
  // project's assets folder.
  QDir dir(QCoreApplication::applicationDirPath());
  for (int i = 0; i < 5; ++i) {
    if (QFile::exists(dir.path() + "/assets/cortex.ctx"))
      return dir.path() + "/assets";
    if (!dir.cdUp())
      break;
  }

  return QString();
}

int main(int argc, char **argv) {
  QApplication application(argc, argv);

  Viewer viewer(findDataDir(application.arguments()));
  viewer.show();

  if (!viewer.modelLoaded())
    return 1; // load errors have already been reported to the user

  return application.exec();
}
