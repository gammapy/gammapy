.. include:: ../references.txt

.. _dev-release:

*****************************
How to make a Gammapy release
*****************************

This page contains step-by-step instructions for how to make a Gammapy release. The procedure shown here is inspired by
the `astropy release scheme <https://docs.astropy.org/en/latest/development/maintainers/releasing.html#release-procedure-for-the-astropy-core-package>`__.
Before starting, ensure you have access to your GitHub token and `gpg key <https://docs.github.com/en/authentication/managing-commit-signature-verification/generating-a-new-gpg-key>`__
generated for your GitHub account.
The general procedure can be broken down into three major steps:


* Feature freeze: freeze the core package features and create a new branch for the release.
  This is typically done few days before the release candidate.
* Release candidate: proposed feature release which should be tested. This is typically done one week before the
  final release.
* Final release.

Some steps differ between the bug fix and feature releases, and the two are detailed accordingly.


Pre-release step
-----------------

Before starting the release procedure, run the ``license_checker`` script to verify that the
license statement appears at the top of every Python file in the ``gammapy/`` directory.

::

  python dev/license_checker.py gammapy

If any files are missing the license statement, they can be fixed automatically using the
``-f`` (or ``--fix``) option.

::

  python dev/license_checker.py gammapy --fix

Commit and push the changes:

::

  git checkout -b license_checker
  git add <FILES>
  git commit -S -m"Run license_checker"
  git push origin license_checker

Then open a pull request to merge these changes into ``main``.

Bug fix releases
----------------

This is meant for small updates to the documentation and bug fixes. PRs and authors on bug fix releases are
automatically counted in the next feature release.

**Feature freeze**

#. Update the author list manually in the  ``CITATION.cff``.

    * You can use the helper script ``dev/authors.py`` for this.

#. To create the changelog, towncrier is utilised on the relevant branch (eg: for a
   bugfix on the 2.0 release). The following workflow should be followed::

     git checkout v2.0.x
     towncrier build --version=<version> --keep
     mv ``CHANGELOG.rst`` ``v2.0.x.rst``

   * As we will create the changelog again for the major release, we should utilise the ``keep`` keyword,
     as to not delete the fragments.
   * To generate the list of contributors for the release run (on same branch)
      ``python dev/contributors.py date_of_last_release date_today``
   * Manually verify the generated list. You may use ``--debug`` to see the email id and the full PR list.
   * Make sure to adjust the changelog for the correct values printed by the above command.
   * The file will still be there if you just checkout to main

   ::

     git checkout main
     git checkout -b add-file-to-main
     git add docs/release-notes/2.0.x.rst
     git commit -m -s 'Add changelog'
     git push origin add-file-to-main

#. Open two separate PRs for each of these changes and mark each with the ``backport-v<version>.x`` label.
   These PRs will be merged and backport to the ``v<version>.x`` branch.

**Branching**

#. Add a new milestone to the `GitHub issue tracker <https://github.com/gammapy/gammapy/milestones>`__ for further
   bugfixes on the same version. Addition to labels is not required.
#. Update your local ``main`` branch to the latest from remote::

    git fetch upstream --tags --prune
    git checkout -B main upstream/main


**Release candidate**

#. This step is common between feature and bug fix releases. Please follow the instructions at the end of this section.

**Final release**

#. Follow the rest of instructions as mentioned below in the section.

Feature releases
----------------

**Feature freeze**

#. Update the author list manually in the  ``CITATION.cff``.

    * You can use the helper script ``dev/authors.py`` for this.

#. On the ``main`` branch, build the changelog using `towncrier` for the version you are about to release::

    towncrier build --version <version>

   * The changelog will be saved as ``docs/release-notes/CHANGELOG.rst``.
   * To generate the list of contributors for the release run (on ``main`` branch)
     ``python dev/contributors.py date_of_last_release date_today``
   * Manually verify the generated list. You may use ``--debug`` to see the email id and the full PR list.
   * Make sure to adjust the changelog for the correct values printed by the above command.
   * Rename the filename from ``CHANGELOG.rst`` to ``vx.y.rst`` and add
     corresponding entry in ``docs/release-notes/index.rst``. Add an ``rst`` file for the next release.

#. Open two separate PRs for each of these changes and mark each with the ``backport-v<version>.x`` label.
   Gather feedback from the Gammapy user and dev community. These PRs will be merged and backport to the
   ``v<version>.x`` branch at the release candidate stage.

**Branching**

#. Add a new milestone to the `GitHub issue tracker <https://github.com/gammapy/gammapy/milestones>`__ for the version
   ``v<version>.x`` (this will also be used for the next bugfix release). Also create a ``backport-v<version>.x``
   `label <https://github.com/gammapy/gammapy/labels>`__, which has the description ``on-merge: backport to
   v<version.x`` to allow for automatic backport triggering.

#. Update your local ``main`` branch to the latest from remote::

    git fetch upstream --tags --prune
    git checkout -B main upstream/main

#. From the github online interface, create a new branch ``v<version>.x``

#. Update the entry for the feature freeze in the
   `Gammapy release calendar <https://github.com/gammapy/gammapy/wiki/Release-Calendar>`__.

**Release candidate**

#. This step is common between feature and bug fix releases. Please follow the instructions at the end of this section.

**Final release**

#. Create a new tag in the `gammapy-data repo <https://github.com/gammapy/gammapy-data>`__, like ``v2.0``
   or ``v2.1``
#. Follow the rest of instructions as mentioned below.


Release candidates
------------------

#. First, make sure you have a
   `gpg key <https://docs.github.com/en/authentication/managing-commit-signature-verification/generating-a-new-gpg-key>`__
   generated for your GitHub account.
#. In the `gammapy-webpage repo <https://github.com/gammapy/gammapy-webpage>`__:

   * Add an entry for the release candidate like ``v1.0rc1`` or ``v1.1rc1`` in the ``download/index.json`` file,
     by copying the entry for ``dev`` tag. As we do not handle release candidates nor bug fix releases for data,
     this still allows to fix bugs in the data during the release candidate testing.
   * In the ``download/install`` folder, copy a previous environment file as ``gammapy-1.0rc1-environment.yml``.
   * Adapt the dependency conda env name and versions as required in this file. Normally, it should be the latest versions of the packages.
     Note that for the release candidates, ``gammapy`` must be included under pip.

#. In the `gammapy repo <https://github.com/gammapy/gammapy>`__, switch to the correct branch and update the ``CITATION.cff`` date and version by running the
   ``dev/prepare-release.py`` script::

    git checkout v2.0.x
    python ./dev/prepare-release.py --release v1.0rc1

   * This should update the date and the version of the `CITATION.cff` file.

#. Commit and push the branch back to GitHub::

    git push upstream v2.0.x

#. Now merge the PR for the changelog, if this has not already been done.

#. Locally create a new release candidate tag on the ``v2.0.x``, like ``v2.0rc1`` for Gammapy and push::

    git tag -s v2.0rc1 -m "Tagging v2.0rc1"
    git push upstream v2.0rc1

#. Once the tag is pushed, the ``release`` action in charge of packaging and uploading to `PyPi <https://pypi.org/>`__
   should be triggered automatically. Once complete, it will trigger the docs build on the  ``gammapy-docs``
   repository.
#. Check the ``Actions`` on `gammapy repo <https://github.com/gammapy/gammapy>`__  and
   `gammapy-docs <https://github.com/gammapy/gammapy-docs>`__  to check that the necessary actions have started.
#. Once the docs build is successful find the ``tutorials_jupyter.zip`` file for the release candidate in the
   `gammapy-docs repo <https://github.com/gammapy/gammapy-docs>`__ and adapt the ``download/index.json`` to point to it.
#. Edit ``docs/stable/index.html`` so that the URL points to the last stable version, e.g.: ``url=../1.3``
   instead of ``url=../${release}``.
#. Update the entry for the release candidate in the
   `Gammapy release calendar <https://github.com/gammapy/gammapy/wiki/Release-Calendar>`__.
#. Create a testing page like
   `Gammapy v2.0rc testing <https://github.com/gammapy/gammapy/wiki/Testing-Gammpy2.0-release>`__.
#. Advertise the release candidate and motivate developers and users to report test fails and bugs and list them
   on the page created before.


Releasing the final version
---------------------------

#. Create a new tag in the `gammapy-benchmarks repo <https://github.com/gammapy/gammapy-benchmarks>`__, like ``v2.0.1``
   or ``v2.1``.

#. In the `gammapy-webpage repo <https://github.com/gammapy/gammapy-webpage>`__:

   * In the ``download/install`` folder, copy a previous environment file as ``gammapy-1.0-environment.yml``.
   * Adapt the dependency conda env name and versions as required in this file. Make sure to move ``gammapy=2.0``
     into the dependencies list.
   * Update the datasets entry in the ``download/index.json`` to point to this new release tag. Also update the
     notebook entry, typically the link extensions are the same between versions.

#. In the `gammapy repo <https://github.com/gammapy/gammapy>`__, switch to the correct branch and update the ``CITATION.cff`` date and version by running the
   ``dev/prepare-release.py`` script::

    git checkout v2.0.x
    python ./dev/prepare-release.py --release v2.0
    git add CITATION.cff
    git commit -s -m "Prepare release v2.0"
    git push

#. Next, you need to manually trigger the ``cffconvert`` workflow
   `here <https://github.com/gammapy/gammapy/actions/workflows/cffconvert.yml>`__,
   selecting the release branch (e.g. ``v2.0.x``) in "Use workflow from".
   This regenerates and validates ``codemeta.json`` and ``.zenodo.json`` from ``CITATION.cff``,
   to allow for the automatic release on Zenodo. The workflow opens a PR against the release branch:
   check that ``codemeta.json`` carries the new ``softwareVersion`` and ``dateModified``, then merge it
   **before** tagging, so that the tag contains the up-to-date metadata.

#. Locally create a new release tag like ``v2.0`` for Gammapy and push the tag to upstream::

    git tag -s v2.0 -m "Tagging v2.0"
    git push upstream v2.0

#. Bring the release metadata back to ``main``. The ``CITATION.cff``, ``codemeta.json`` and ``.zenodo.json``
   files updated above only live on the release branch, whereas metadata harvesters (e.g. the OSSR or
   software metadata quality checkers) read the default branch. Open a PR against ``main`` with these
   three files taken from the release tag::

    git fetch upstream
    git checkout -b release-metadata-v2.0 upstream/main
    git checkout v2.0 -- CITATION.cff codemeta.json .zenodo.json
    git diff --cached upstream/main
    git commit -s -m "Update citation metadata for v2.0"
    git push origin release-metadata-v2.0

   Check the diff before committing: changes made on ``main`` since the release branch was created
   (e.g. new authors in ``CITATION.cff``) must be kept. If ``CITATION.cff`` differs, keep the ``main``
   version with only the release ``version`` and ``date-released``, and re-run the ``cffconvert``
   workflow on ``main`` instead of copying ``codemeta.json`` and ``.zenodo.json``.

#. In the `gammapy-docs repo <https://github.com/gammapy/gammapy-docs>`__:

   * Wait for the triggered ``release`` docs build to finish. Do **not** proceed to next step before the build finishes.
   * Edit ``docs/stable/switcher.json`` to add the new version.
   * Edit ``docs/stable/index.html`` so that the url points to the new version.

#. In the `gammapy-webpage repo <https://github.com/gammapy/gammapy-webpage>`__:

   * Find the ``tutorials_jupyter.zip`` file for the new release in the
     `gammapy-docs repo <https://github.com/gammapy/gammapy-docs>`__ and confirm the link in
     ``download/index.json`` is correct.
   * Mention the release on the front page and on the news page. Edit the ``news.html`` and ``index.html`` to
     include the correct version numbers.

#. Update the entry for the actual release in the
   `Gammapy release calendar <https://github.com/gammapy/gammapy/wiki/Release-Calendar>`__.

#. Finally:

   * The Gammapy conda-forge package at https://github.com/conda-forge/gammapy-feedstock should be automatically
     updated within hours and a PR opened. Check that this is the case and if not, perform the manual update of the
     recipe meta.yaml on your gammapy-feedstock fork and open the PR.
     Finally, when all tests for all distributions run successfully, merge the PR.
   * Encourage the Gammapy developers to try out the new stable version (update and run tests) via the GitHub
     issue for the release and wait a day or two for feedback.


Post release
------------

Steps for the day to announce the release:

#. Send release announcement to the Gammapy mailing list and on Gammapy Slack.
#. If it's a big release with important new features,
   also send the release announcement to the following mailing lists
   (decide on a case by case basis, if it's relevant to the group of people):

   * https://groups.google.com/forum/#!forum/astropy-dev
   * CTAO AS WG list (cta-wg-as@cta-observatory.org)
   * hess-forum list (hess-forum@lsw.uni-heidelberg.de)
#. Make sure the release milestone and issue is closed on GitHub.
#. Update these release notes with any useful infos / steps that you learned
   while making the release (ideally try to script / automate the task or check,
   e.g. as a ``make release-check-xyz`` target).
#. Update the version numbers in `gammapy-webpage repo <https://github.com/gammapy/gammapy-webpage>`__ ``master``
   branch to allow the Binder ``Dockerfile`` to be updated:

   * In `gammapy-webpage repo <https://github.com/gammapy/gammapy-webpage>`__ update the
     ``master`` branch::

       git checkout master
       git pull

   * Update the four files: ``postBuild``, ``requirements.txt``, ``runtime.txt``, and ``start`` in the ``master`` branch::

       git add postBuild requirements.txt runtime.txt start
       git commit -s -m "Update binder configuration for new release"
       git push origin master

   * Tag the new version and push to the upstream repository::

       git tag -s v1.3 -m "Tagging v1.3"
       git push --tags
#. Find a release manager for the next release, assign the release issue to them,
   and ideally put a tentative date (to help developers plan their time for the
   coming weeks and months).
#. Start working on the next release.
