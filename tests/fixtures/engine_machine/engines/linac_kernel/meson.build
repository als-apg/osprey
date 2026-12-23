project(
  'linac-kernel',
  'c',
  version: run_command('version.py', check: true).stdout().strip(),
  meson_version: '>=1.1.0',
  default_options: ['buildtype=release', 'c_std=c11'],
)

py = import('python').find_installation(pure: false)
gsl = dependency('gsl', method: 'pkg-config')

py.extension_module(
  '_kernel',
  'src/linac_kernel/_kernel.c',
  dependencies: [gsl, py.dependency()],
  install: true,
  subdir: 'linac_kernel',
)
py.install_sources('src/linac_kernel/__init__.py', subdir: 'linac_kernel')
