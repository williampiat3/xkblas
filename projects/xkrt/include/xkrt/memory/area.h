/* ************************************************************************** */
/*                                                                            */
/*   area.h                                                                   */
/*                                                                   .-*-.    */
/*   Author: Romain PEREIRA <romain.pereira@inria.fr>              .'* *.'    */
/*                                                              __/_*_*(_     */
/*   Created: 2024/12/17 13:03:44 by Romain PEREIRA            / _______ \    */
/*   Updated: 2025/03/04 23:58:08 by Romain PEREIRA            \_)     (_/    */
/*                                                                            */
/*   License: CeCILL-C                                                        */
/*                                                                            */
/* ************************************************************************** */

#ifndef __XKRT_AREA_H__
# define __XKRT_AREA_H__

# include <aml/higher/allocator.h>

///////////////////////////
// Driver devices memory //
///////////////////////////

typedef struct aml_allocator_chunk xkrt_area_chunk_t;

typedef struct  xkrt_area_t
{
    struct aml_allocator *allocator;

}               xkrt_area_t;

#endif /* __XKRT_AREA_H__ */
