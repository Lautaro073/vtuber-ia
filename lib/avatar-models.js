// Versiones 3D de NYRA que se eligen en la pestaña Modelos del panel. El catálogo es public/avatar3d/avatar-models.json:
// sumar una versión o una ropa ahí alcanza para que aparezca, sin reiniciar. La primera es la que sale si nunca se eligió.
export function findAvatarModel(list, pick) {
  const model = list.find(m => m.id === pick?.model);
  const outfit = model?.outfits.find(o => o.id === pick?.outfit);
  return outfit ? { model: model.id, outfit: outfit.id } : null;
}
