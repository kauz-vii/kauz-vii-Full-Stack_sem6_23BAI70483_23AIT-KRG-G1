import { useState } from 'react'

/**
 * Custom hook for form handling.
 * @param {object} initialValues - initial form state values
 * @param {function} onSubmit - callback to run when form is submitted
 */
export function useForm(initialValues, onSubmit) {
  const [values, setValues] = useState(initialValues)

  const handleChange = (event) => {
    const { name, value } = event.target
    setValues((prev) => ({ ...prev, [name]: value }))
  }

  const reset = () => setValues(initialValues)

  const handleSubmit = (event) => {
    event.preventDefault()
    onSubmit(values)
    reset()
  }

  return { values, handleChange, handleSubmit, reset }
}
