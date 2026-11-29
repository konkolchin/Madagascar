## HIP port

This fork builds a HIP version of selected GPU programs. The CUDA sources are unchanged. The HIP build is opt-in: set `HIPCC` to `hipcc` and run the normal install. With `HIPCC` unset, the CPU and CUDA builds stay as they are upstream.

The HIP programs are `sfgpufd3d_hip`, `sfgpurtm_hip`, `sfgenshots_hip`, `sfgpufwi_hip`, `sfgpuktmig_hip`, `sfewefd2d_gpu_hip`, and `sfewefd3d_gpu_p2p_hip`. Kirchhoff migration uses HIP texture objects. The CUDA target `sfgpuktmig` stays out of the build, which is how upstream leaves it on CUDA 12 and later. The 3-D elastic halo exchange remains a device-to-device copy with `hipMemcpyDefault`.

The table below compares this fork on a Radeon RX 7900 XTX with the original CUDA programs on an RTX 4080. Both sides ran the same small models. A match means the largest absolute difference is within 1% of the larger peak, the same bar used for the CPU reference in [2D3D-TI-FD-RTM-cuda](https://github.com/konkolchin/2D3D-TI-FD-RTM-cuda).

| Output | Max abs / larger peak |
|---|---:|
| Elastic 2-D seismogram | 0.0001% |
| Elastic 3-D seismogram, one GPU | 0.0002% |
| FWI shot gather | 0.0003% |
| FWI velocity after 4 iterations | 0.0008% |
| RTM image, away from a 6-cell border | 0.0003% |

On these outputs the HIP result matches the CUDA result. Two full-grid outputs sit outside that bar. The RTM image differs by 17% of its peak and the RTM Laplacian by 34%; both differences are the top row, `z = 0`, and the image peak value and location are the same on both GPUs. The four FWI objective samples differ by 1.97% of the initial value 1, while the velocity volumes in the table still match. `sfgpuktmig` has no CUDA binary on CUDA 13, so Kirchhoff is not in the table. These models finish in a fraction of a second; the 4080 shot timer was the shorter one (RTM 0.013 s on the 4080, 0.021 s on the 7900).

For questions, write to konkolchin@luxoft.com.

<p align="center">
  <img src=https://ahay.org//wikilocal/style/Madagascar2.png>
</p>

Madagascar
==========
[![CircleCI](https://img.shields.io/circleci/project/github/ahay/src/master.svg?label=Circle%20CI)](https://circleci.com/gh/ahay/src)
[![SourceForge](https://img.shields.io/sourceforge/dt/rsf.svg)](https://sourceforge.net/projects/rsf/)
[![codecov](https://codecov.io/gh/ahay/src/branch/master/graph/badge.svg?token=sY69nxugpL)](https://codecov.io/gh/ahay/src)
[![join slack](https://img.shields.io/badge/slack-Madagascar-orange.svg?logo=slack )](https://join.slack.com/t/ahayorg/shared_invite/zt-hkyvgitg-M2E_TTgg6G1pL2664ax~QQ)

###  A package for reproducible geophysical data analysis

https://ahay.org

## What is Madagascar?

**Madagascar** is an open-source software package for multidimensional data analysis and reproducible computational experiments. Its mission is to provide

* a convenient and powerful environment
* a convenient technology transfer tool

for researchers working with digital image and data processing in geophysics and related fields. Technology developed using the Madagascar project management system is transferred in the form of recorded processing histories, which become "computational recipes" to be verified, exchanged, and modified by the users.

## Design Principles

* Madagascar is a <ins>modern</ins> package. It started in 2003 and was publicly released in 2006. It was developed almost entirely from scratch. It is a relatively new package that follows modern software engineering practices such as module encapsulation and test-driven development. The rapid growth of a project of this scope (more than 1,000 main programs and more than 5,000 tests) would not be possible without standing on the shoulders of giants and learning from the 30 years of previous experience in open packages such as SEPlib and Seismic Unix. We have borrowed and reimplemented functionality and ideas from these other packages.

* Madagascar is a <ins>test-driven</ins> package. Test-driven development is not only an agile software programming practice but also a way of bringing a scientific foundation to geophysical research that involves numerical experiments. Bringing reproducibility and peer review, the backbone of any real science, to computational geophysics is the primary motivation for Madagascar's development. The package consists of two levels: low-level main programs (typically developed in the C programming language and working as data filters) and high-level processing flows (described using the Python programming language) that combine main programs and unambiguously document data processing histories for testing and reproducibility. Experience shows that high-level programming is easily mastered even by beginning students without any previous programming experience.

* Madagascar is an <ins>open-source</ins> package. It is distributed under the standard GPL open-source license, which does not restrict the usage and modification of the code. Moreover, access to modifying the source repository is not controlled by one organization but shared equally among developers. Sharing the responsibility enables an open collaboration among different groups spread worldwide, in the true spirit of the open-source movement.

* Madagascar uses a <ins>simple, flexible, and universal</ins> data format that can handle very large datasets but is not tied specifically to seismic data or any other particular kind. This "regularly sampled" format is borrowed from the traditional SEPlib. A universal data format allows us to share general-purpose data processing tools with scientists and engineers from other disciplines.

## Where to get more information about Madagascar

The primary source of information is the website:

https://ahay.org/

Additional information:

* Users' mailing list ("RSF-user"): https://lists.sourceforge.net/lists/listinfo/rsf-user

* Developers' mailing list ("RSF-devel"): https://lists.sourceforge.net/lists/listinfo/rsf-devel

* Development blog: https://ahay.org/blog/

## Compiling, Building, Installing and Testing

See the INSTALL.txt document for build instructions.

## History

While written from scratch, Madagascar borrows ideas from the design of SEPlib, a publicly available software package maintained by Bob Clapp at the Stanford Exploration Project (SEP). Generations of SEP students and researchers contributed to SEPlib. The most significant contributions came from Rob Clayton, Jon Claerbout, Dave Hale, Stew Levin, Rick Ottolini, Joe Dellinger, Steve Cole, Dave Nichols, Martin Karrenbach, Biondo Biondi, and Bob Clapp.

Madagascar was started in 2003 under the name RSF (Regularly Sampled Format) by Sergey Fomel. Since then, many other people have contributed to it. See the AUTHORS.txt file for an incomplete list.
