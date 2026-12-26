/* SPDX-License-Identifier: GPL-3.0-or-later */
#ifndef KORRINGA_EXPORT_H
#define KORRINGA_EXPORT_H

/**
 * @file export.h
 * @brief Shared library symbol visibility and deprecation attributes for korringa.
 */

#if defined(KORRINGA_STATIC)
  #define KORRINGA_API
  #define KORRINGA_LOCAL
#elif defined(_WIN32) || defined(__CYGWIN__)
  #if defined(KORRINGA_BUILDING_DLL)
    #define KORRINGA_API __declspec(dllexport)
  #else
    #define KORRINGA_API __declspec(dllimport)
  #endif
  #define KORRINGA_LOCAL
#else
  #if (defined(__GNUC__) && __GNUC__ >= 4) || defined(__clang__)
    #define KORRINGA_API __attribute__((visibility("default")))
    #define KORRINGA_LOCAL __attribute__((visibility("hidden")))
  #else
    #define KORRINGA_API
    #define KORRINGA_LOCAL
  #endif
#endif

#if defined(_MSC_VER)
  #define KORRINGA_DEPRECATED __declspec(deprecated)
#elif defined(__GNUC__) || defined(__clang__)
  #define KORRINGA_DEPRECATED __attribute__((deprecated))
#else
  #define KORRINGA_DEPRECATED
#endif

#endif /* KORRINGA_EXPORT_H */
