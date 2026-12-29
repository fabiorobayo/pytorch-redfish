# History

## 0.0.1 (2025-09-16)

* First release on test PyPI.

## 0.0.3 (2025-11-30)

* Fixed GitHub actions workflow to publish only on tags, and added a workflow to run tests on pull requests.

## 0.0.4 (2025-03-08)

* Quick refactor and cleanup of repo. Added some documentation to the main optimizer class.
* First release on PyPI.

## 0.0.5 (2025-06-06)

* Added support for custom loss functions in the RedFish optimizer. Now you can pass a callable as the loss function, and it will be used to compute the loss during optimization.
* Set up versioning with Hatch, so that the version number is automatically updated based on Git tags. The version number is now stored in `src/pytorch_redfish/__init__.py`, and the `pyproject.toml` file has been updated to use Hatch for versioning.
* Separated 'adaptive_damping' from 'damping_update_factor'
